from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class TextEmbedder(Protocol):
    """Backend-agnostic text embedding contract shared across PyTorch, ONNX, and future core.

    Notes:
        - `@runtime_checkable` checks attribute/method presence at runtime; argument/return
          types are enforced statically by type checkers (mypy/pyright).
        - Properties are declared read-only (`@property`) so both plain instance attributes
          and `@property` implementations satisfy static and runtime protocol checks.
        - `model_fingerprint` is guarded under `if TYPE_CHECKING:` because in Python 3.10/3.11
          `@runtime_checkable` `isinstance()` uses `hasattr()`, which evaluates `@property`
          getters and would trigger lazy disk I/O (SHA-256 hashing). Static type checkers still
          enforce `model_fingerprint: str`; callers needing runtime presence checks without
          evaluation should use `inspect.getattr_static()`.
    """

    @property
    def embedding_size(self) -> int: ...

    @property
    def strip_spaces(self) -> bool: ...

    @property
    def maxlen(self) -> int: ...

    if TYPE_CHECKING:
        @property
        def model_fingerprint(self) -> str: ...

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text into an L2-normalized float32 1D vector of shape (embedding_size,)."""
        ...

    def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 2D vectors of shape (N, embedding_size)."""
        ...
