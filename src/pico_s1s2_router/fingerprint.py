from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any, Iterable, Optional

FINGERPRINT_VERSION: str = "fp1"
_DOMAIN_PREFIX: bytes = b"pico-intent-fingerprint:fp1\n"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase SHA-256 hex digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase SHA-256 hex digest by streaming a file."""
    file_path = Path(path)
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_named_arrays(items: Iterable[tuple[str, tuple[int, ...], str, bytes]]) -> str:
    """Compute a collision-free SHA-256 digest over named tensor/array buffers."""
    h = hashlib.sha256()
    for key, shape, dtype_str, raw_bytes in items:
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(repr(shape).encode("ascii"))
        h.update(b"\0")
        h.update(dtype_str.encode("ascii"))
        h.update(b"\0")
        h.update(struct.pack("<Q", len(raw_bytes)))
        h.update(raw_bytes)
    return h.hexdigest()


def resolve_tokenizer_digest(
    sp_processor: Any = None,
    sp_model_path: Optional[str | Path] = None,
    tokenizer_sha256: Optional[str] = None,
) -> tuple[str, str]:
    """Resolve (tokenizer_digest, tokenizer_source) with zero-I/O preference."""
    if tokenizer_sha256 is not None:
        return tokenizer_sha256, "file_sha256"

    if sp_processor is not None and hasattr(sp_processor, "serialized_model_proto"):
        proto = sp_processor.serialized_model_proto()
        if isinstance(proto, (bytes, bytearray)) and len(proto) > 0:
            return sha256_bytes(bytes(proto)), "file_sha256"

    if sp_model_path is not None:
        return sha256_file(sp_model_path), "file_sha256"

    if sp_processor is not None:
        eos_attr = getattr(sp_processor, "eos_id", None)
        eos_id = eos_attr() if callable(eos_attr) else eos_attr
        ident = f"{type(sp_processor).__module__}.{type(sp_processor).__qualname__}:eos={eos_id}"
        return sha256_bytes(ident.encode("utf-8")), "in_memory_custom"

    raise ValueError("Cannot resolve tokenizer digest: provide tokenizer_sha256, sp_processor, or sp_model_path")


def _norm_token(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    norm = value.strip().lower()
    if not norm:
        raise ValueError(f"{field_name} must be a non-empty string")
    return norm


def _norm_digest(digest: str, source: str, field_name: str) -> str:
    if not isinstance(digest, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    norm = digest.strip().lower()
    if source in ("file_sha256", "in_memory_state_dict"):
        if not _HEX64_RE.match(norm):
            raise ValueError(f"{field_name} must be a 64-character hex SHA-256 digest for source={source!r}")
    elif source == "in_memory_custom":
        if not norm:
            raise ValueError(f"{field_name} must be non-empty for source='in_memory_custom'")
    else:
        raise ValueError(f"Unsupported {field_name} source: {source!r}")
    return norm


def compute_model_fingerprint(
    weights_digest: str,
    tokenizer_digest: str,
    variant: str,
    embedding_size: int,
    strip_spaces: bool,
    maxlen: int,
    weights_source: str = "file_sha256",
    tokenizer_source: str = "file_sha256",
    preprocessing_version: str = "v1",
) -> str:
    """Compute deterministic path-independent model fingerprint without disk I/O."""
    emb_dim = int(embedding_size)
    if emb_dim <= 0:
        raise ValueError(f"embedding_size must be > 0, got {embedding_size!r}")

    max_len = int(maxlen)
    if max_len <= 0:
        raise ValueError(f"maxlen must be > 0, got {maxlen!r}")

    w_src = _norm_token(weights_source, "weights_source")
    if w_src not in ("file_sha256", "in_memory_state_dict"):
        raise ValueError(f"Unsupported weights_source: {weights_source!r}")

    t_src = _norm_token(tokenizer_source, "tokenizer_source")
    if t_src not in ("file_sha256", "in_memory_custom"):
        raise ValueError(f"Unsupported tokenizer_source: {tokenizer_source!r}")

    payload = {
        "embedding_size": emb_dim,
        "maxlen": max_len,
        "preprocessing_version": _norm_token(preprocessing_version, "preprocessing_version"),
        "strip_spaces": bool(strip_spaces),
        "tokenizer_digest": _norm_digest(tokenizer_digest, t_src, "tokenizer_digest"),
        "tokenizer_source": t_src,
        "variant": _norm_token(variant, "variant"),
        "weights_digest": _norm_digest(weights_digest, w_src, "weights_digest"),
        "weights_source": w_src,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    digest_hex = hashlib.sha256(_DOMAIN_PREFIX + canonical).hexdigest()
    return f"{FINGERPRINT_VERSION}:{digest_hex}"


def compute_model_fingerprint_from_files(
    weights_path: str | Path,
    sp_model_path: str | Path,
    variant: str,
    embedding_size: int,
    strip_spaces: bool,
    maxlen: int,
    preprocessing_version: str = "v1",
) -> str:
    """Compute deterministic model fingerprint by hashing weight and tokenizer files."""
    weights_digest = sha256_file(weights_path)
    tokenizer_digest = sha256_file(sp_model_path)
    return compute_model_fingerprint(
        weights_digest=weights_digest,
        tokenizer_digest=tokenizer_digest,
        variant=variant,
        embedding_size=embedding_size,
        strip_spaces=strip_spaces,
        maxlen=maxlen,
        weights_source="file_sha256",
        tokenizer_source="file_sha256",
        preprocessing_version=preprocessing_version,
    )
