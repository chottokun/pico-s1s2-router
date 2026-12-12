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
    ):
        self.model = model
        self.sp = sp_processor
        self.maxlen = maxlen
        self.strip_spaces = strip_spaces

    @classmethod
    def from_pretrained(
        cls,
        sp_model_path: str | Path,
        weights_path: Optional[str | Path] = None,
        config_dict: Optional[dict] = None,
        maxlen: int = 128,
        strip_spaces: bool = False,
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
        return cls(model=model, sp_processor=sp, maxlen=maxlen, strip_spaces=strip_spaces)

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

    def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
        """Inference-mode unpadded numpy embeddings [N, D]."""
        text_list = list(texts)
        if not text_list:
            emb_dim = (
                self.model.base.config.embedding_size
                if isinstance(self.model, ResidualBottleneckAdapter)
                else self.model.config.embedding_size
            )
            return np.zeros((0, emb_dim), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            return np.vstack([self.encode_tensor(t).cpu().numpy() for t in text_list])
