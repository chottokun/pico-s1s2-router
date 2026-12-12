import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .fingerprint import compute_model_fingerprint, resolve_tokenizer_digest, sha256_file


class OnnxPicoIntentEmbedder:
    """High-speed CPU ONNX Runtime FP32 embedder (batch=1 unpadded, strip_spaces supported)."""

    def __init__(
        self,
        onnx_path: str | Path,
        sp_processor: spm.SentencePieceProcessor,
        maxlen: int = 128,
        strip_spaces: bool = True,
        intra_op_threads: int = 1,
        *,
        sp_model_path: Optional[str | Path] = None,
        variant: Optional[str] = None,
        weights_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
    ):
        self.onnx_path = Path(onnx_path)
        self.sp = sp_processor
        self.maxlen = maxlen
        self.strip_spaces = strip_spaces
        self._sp_model_path = Path(sp_model_path) if sp_model_path is not None else None
        self._variant = variant
        self._weights_sha256 = weights_sha256
        self._tokenizer_sha256 = tokenizer_sha256
        self._cached_weights_sha256: Optional[str] = None
        self._cached_tokenizer_digest: Optional[tuple[str, str]] = None

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        self.embedding_size = int(out_shape[-1]) if isinstance(out_shape[-1], int) else 1024

    @property
    def model_fingerprint(self) -> str:
        variant = self._variant if self._variant is not None else "onnx_fp32"
        if self._weights_sha256 is not None:
            weights_digest = self._weights_sha256
        else:
            if self._cached_weights_sha256 is None:
                self._cached_weights_sha256 = sha256_file(self.onnx_path)
            weights_digest = self._cached_weights_sha256

        if self._cached_tokenizer_digest is None:
            self._cached_tokenizer_digest = resolve_tokenizer_digest(
                sp_processor=self.sp,
                sp_model_path=self._sp_model_path,
                tokenizer_sha256=self._tokenizer_sha256,
            )
        tokenizer_digest, tokenizer_source = self._cached_tokenizer_digest

        return compute_model_fingerprint(
            weights_digest=weights_digest,
            tokenizer_digest=tokenizer_digest,
            variant=variant,
            embedding_size=self.embedding_size,
            strip_spaces=self.strip_spaces,
            maxlen=self.maxlen,
            weights_source="file_sha256",
            tokenizer_source=tokenizer_source,
        )

    @classmethod
    def from_pretrained(
        cls,
        onnx_path: str | Path,
        sp_model_path: str | Path,
        maxlen: int = 128,
        strip_spaces: bool = True,
        intra_op_threads: int = 1,
        *,
        variant: Optional[str] = None,
        weights_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
    ) -> "OnnxPicoIntentEmbedder":
        sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
        return cls(
            onnx_path=onnx_path,
            sp_processor=sp,
            maxlen=maxlen,
            strip_spaces=strip_spaces,
            intra_op_threads=intra_op_threads,
            sp_model_path=sp_model_path,
            variant=variant,
            weights_sha256=weights_sha256,
            tokenizer_sha256=tokenizer_sha256,
        )

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text into an L2-normalized float32 1D vector of shape (embedding_size,)."""
        if self.strip_spaces:
            text = re.sub(r"\s+", "", text)
        enc = self.sp.encode(text)[: self.maxlen] or [self.sp.eos_id()]
        ids = np.array([enc], dtype=np.int64)
        feed = {self.input_names[0]: ids}
        if len(self.input_names) > 1:
            feed[self.input_names[1]] = np.ones_like(ids, dtype=np.int64)
        out = self.session.run([self.output_name], feed)[0][0]
        out = np.asarray(out, dtype=np.float32)
        out = out / (np.linalg.norm(out) + 1e-12)
        return np.ascontiguousarray(out, dtype=np.float32)

    def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
        """Unpadded single-sentence ONNX Runtime FP32 encoding [N, D]."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.embedding_size), dtype=np.float32)
        return np.vstack([self.encode_one(t) for t in text_list])


class _OnnxExportWrapper(nn.Module):
    """Wraps PicoIntentModel or ResidualBottleneckAdapter to emit L2-normalized embeddings."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if isinstance(self.model, ResidualBottleneckAdapter):
            out = self.model.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = F.normalize(out.max(dim=1).values, dim=-1)
            delta = self.model.up(F.gelu(self.model.down(h)))
            return F.normalize(h + delta, dim=-1)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return F.normalize(out.max(dim=1).values, dim=-1)


def export_pico_intent_onnx_fp32(
    embedder: PicoIntentEmbedder,
    out_onnx_path: str | Path,
    opset_version: int = 18,
) -> Path:
    """Export a PyTorch PicoIntentEmbedder (base or adapted) to FP32 ONNX."""
    out_path = Path(out_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    embedder.model.eval()
    wrapper = _OnnxExportWrapper(embedder.model).eval()

    dummy_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids, dtype=torch.long)
    # dynamo=True is required because dynamo=False (TorchScript exporter)
    # fails on aten::rms_norm at opset 18.
    dyn = torch.export.Dim.DYNAMIC
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_shapes=(
            {0: dyn, 1: dyn},
            {0: dyn, 1: dyn},
        ),
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=True,
    )

    # Inline any external weight data (.onnx.data) into a single self-contained .onnx file.
    import onnx

    data_path = Path(f"{out_path}.data")
    model = onnx.load(str(out_path), load_external_data=True)
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path
