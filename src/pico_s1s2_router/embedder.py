import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .configuration_pico_intent import PicoIntentConfig
from .fingerprint import (
    compute_model_fingerprint,
    hash_named_arrays,
    resolve_tokenizer_digest,
    sha256_file,
)
from .modeling_pico_intent import PicoIntentModel


class ResidualBottleneckAdapter(nn.Module):
    """Frozen-backbone lightweight residual adapter (1024 -> rank -> 1024, zero-init)."""

    def __init__(self, base_model: PicoIntentModel, rank: int = 32, dropout: float = 0.15):
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False
        emb_dim = base_model.config.embedding_size
        self.down = nn.Linear(emb_dim, rank)
        self.up = nn.Linear(rank, emb_dim)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward_single(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = F.normalize(out.max(dim=1).values[0], dim=-1)
        delta = self.up(self.drop(F.gelu(self.down(h))))
        return F.normalize(h + delta, dim=-1)


class PicoIntentEmbedder:
    """Batch=1 unpadded embedder wrapper to eliminate padding-length drift in PicoIntentModel."""

    def __init__(
        self,
        model: nn.Module,
        sp_processor: spm.SentencePieceProcessor,
        maxlen: int = 128,
        strip_spaces: bool = False,
        *,
        variant: Optional[str] = None,
        weights_path: Optional[str | Path] = None,
        sp_model_path: Optional[str | Path] = None,
        weights_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
    ):
        self.model = model
        self.sp = sp_processor
        self.maxlen = maxlen
        self.strip_spaces = strip_spaces
        self._variant = variant
        self._weights_path = Path(weights_path) if weights_path is not None else None
        self._sp_model_path = Path(sp_model_path) if sp_model_path is not None else None
        self._weights_sha256 = weights_sha256
        self._tokenizer_sha256 = tokenizer_sha256
        self._cached_file_weights_sha256: Optional[str] = None
        self._cached_tokenizer_digest: Optional[tuple[str, str]] = None

    @property
    def embedding_size(self) -> int:
        return int(
            self.model.base.config.embedding_size
            if isinstance(self.model, ResidualBottleneckAdapter)
            else self.model.config.embedding_size
        )

    @property
    def model_fingerprint(self) -> str:
        variant = self._variant
        if variant is None:
            variant = "pytorch_adapter" if isinstance(self.model, ResidualBottleneckAdapter) else "pytorch_fp32"

        if self._weights_sha256 is not None:
            weights_digest = self._weights_sha256
            weights_source = "file_sha256"
        elif self._weights_path is not None:
            if self._cached_file_weights_sha256 is None:
                self._cached_file_weights_sha256 = sha256_file(self._weights_path)
            weights_digest = self._cached_file_weights_sha256
            weights_source = "file_sha256"
        else:
            items = (
                (
                    k,
                    tuple(t.shape),
                    str(t.dtype),
                    t.detach().cpu().contiguous().numpy().tobytes(),
                )
                for k, t in sorted(self.model.state_dict().items())
            )
            weights_digest = hash_named_arrays(items)
            weights_source = "in_memory_state_dict"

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
            weights_source=weights_source,
            tokenizer_source=tokenizer_source,
        )

    @classmethod
    def from_pretrained(
        cls,
        sp_model_path: str | Path,
        weights_path: Optional[str | Path] = None,
        config_dict: Optional[dict] = None,
        maxlen: int = 128,
        strip_spaces: bool = False,
        *,
        variant: Optional[str] = None,
        weights_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
    ) -> "PicoIntentEmbedder":
        cfg_kwargs = config_dict or {
            "vocab_size": 3072,
            "projections": 10,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 1,
            "num_hidden_layers": 2,
            "embedding_size": 1024,
        }
        cfg = PicoIntentConfig(**cfg_kwargs)
        model = PicoIntentModel(cfg)
        if weights_path is not None:
            model.load_state_dict(load_file(str(weights_path)))
        model.eval()
        sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
        return cls(
            model=model,
            sp_processor=sp,
            maxlen=maxlen,
            strip_spaces=strip_spaces,
            variant=variant,
            weights_path=weights_path,
            sp_model_path=sp_model_path,
            weights_sha256=weights_sha256,
            tokenizer_sha256=tokenizer_sha256,
        )

    def encode_tensor(self, text: str) -> torch.Tensor:
        """Differentiable single-sentence L2-normalized embedding (unpadded)."""
        if self.strip_spaces:
            text = re.sub(r"\s+", "", text)
        enc = self.sp.encode(text)[: self.maxlen] or [self.sp.eos_id()]
        ids = torch.tensor([enc], dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.long)
        if isinstance(self.model, ResidualBottleneckAdapter):
            return self.model.forward_single(ids, mask)
        out = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        return F.normalize(out.max(dim=1).values[0], dim=-1)

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text into an L2-normalized float32 1D vector of shape (embedding_size,)."""
        self.model.eval()
        with torch.no_grad():
            vec = self.encode_tensor(text).detach().cpu().numpy()
        return np.ascontiguousarray(vec, dtype=np.float32)

    def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
        """Inference-mode unpadded numpy embeddings [N, D]."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.embedding_size), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            return np.vstack(
                [self.encode_tensor(t).detach().cpu().numpy().astype(np.float32, copy=False) for t in text_list]
            )
