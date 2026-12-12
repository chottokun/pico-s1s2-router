import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from safetensors.torch import load_file, save_file

from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .guards import CodeOrMathGuard, GuardRule, MaxCharLengthGuard, RegexGuard
from .router import System1System2Router


def _serialize_guards(guards: Sequence[GuardRule]) -> list[dict]:
    out = []
    for g in guards:
        if isinstance(g, MaxCharLengthGuard):
            out.append({"type": "max_char_length", "name": g.name, "max_chars": g.max_chars})
        elif isinstance(g, RegexGuard):
            out.append({"type": "regex", "name": g.name, "patterns": g.patterns})
        elif isinstance(g, CodeOrMathGuard):
            out.append({"type": "code_or_math", "name": g.name})
    return out


def _deserialize_guards(items: list[dict]) -> list[GuardRule]:
    guards: list[GuardRule] = []
    for it in items:
        t = it.get("type")
        if t == "max_char_length":
            guards.append(MaxCharLengthGuard(max_chars=int(it["max_chars"]), name=it["name"]))
        elif t == "regex":
            guards.append(RegexGuard(name=it["name"], patterns=it["patterns"]))
        elif t == "code_or_math":
            guards.append(CodeOrMathGuard(name=it["name"]))
    return guards


def save_s1s2_cartridge(
    router: System1System2Router,
    sp_model_path: str | Path,
    out_dir: str | Path,
    generation: int = 0,
    extra_meta: Optional[dict] = None,
    export_onnx: bool = False,
) -> Dict[str, float]:
    """Save a portable S1/S2 Routing Cartridge (< 1 MiB)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sp_dst = out / "tokenizer.model"
    if Path(sp_model_path).resolve() != sp_dst.resolve():
        shutil.copy2(sp_model_path, sp_dst)

    is_adapter = isinstance(router.embedder.model, ResidualBottleneckAdapter)
    weights_path = out / ("adapter.safetensors" if is_adapter else "weights.safetensors")
    if is_adapter:
        adapter_state = {
            k: v
            for k, v in router.embedder.model.state_dict().items()
            if not k.startswith("base.")
        }
        save_file(adapter_state, str(weights_path))
        model_cfg = router.embedder.model.base.config.to_dict()
    else:
        save_file(router.embedder.model.state_dict(), str(weights_path))
        model_cfg = router.embedder.model.config.to_dict()

    np.savez_compressed(
        out / "prototypes.npz",
        C_mean=router.C_mean,
        s2_vecs=router.s2_vecs,
    )

    meta = {
        "schema": "pico-s1s2-router/v1",
        "generation": generation,
        "is_adapter": is_adapter,
        "model_config": model_cfg,
        "router_params": {
            "wb": router.wb,
            "tau_abs": router.tau_abs,
            "s2_margin": router.s2_margin,
            "strip_spaces": router.embedder.strip_spaces,
            "guards": _serialize_guards(router.guards),
        },
        "s1_profiles": router.s1_profiles,
        "s2_boundary_examples": router.s2_boundary_examples,
    }
    if extra_meta:
        meta["extra"] = extra_meta

    onnx_kb = 0.0
    if export_onnx:
        from .onnx_embedder import export_pico_intent_onnx_fp32

        onnx_dst = export_pico_intent_onnx_fp32(router.embedder, out / "model_fp32.onnx")
        meta["has_onnx"] = True
        onnx_kb = onnx_dst.stat().st_size / 1024.0

    (out / "cartridge.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sizes_kb = {
        "tokenizer_kb": sp_dst.stat().st_size / 1024.0,
        "weights_kb": weights_path.stat().st_size / 1024.0,
        "prototypes_kb": (out / "prototypes.npz").stat().st_size / 1024.0,
        "metadata_kb": (out / "cartridge.json").stat().st_size / 1024.0,
    }
    if export_onnx:
        sizes_kb["onnx_kb"] = onnx_kb
    sizes_kb["total_kb"] = sum(sizes_kb.values())
    return sizes_kb


def load_s1s2_cartridge(
    cartridge_dir: str | Path,
    base_weights_path: Optional[str | Path] = None,
    extra_guards: Optional[Sequence[GuardRule]] = None,
    use_onnx: bool = False,
    intra_op_threads: int = 1,
) -> tuple[System1System2Router, dict]:
    """Load an S1/S2 Routing Cartridge into an active System1System2Router."""
    cdir = Path(cartridge_dir)
    meta = json.loads((cdir / "cartridge.json").read_text(encoding="utf-8"))
    sp_path = cdir / "tokenizer.model"
    rp = meta["router_params"]
    strip_spaces = bool(rp.get("strip_spaces", True))

    onnx_path = cdir / "model_fp32.onnx"
    if use_onnx:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found in cartridge: {onnx_path}")
        from .onnx_embedder import OnnxPicoIntentEmbedder

        embedder = OnnxPicoIntentEmbedder.from_pretrained(
            onnx_path=onnx_path,
            sp_model_path=sp_path,
            strip_spaces=strip_spaces,
            intra_op_threads=intra_op_threads,
        )
    elif meta.get("is_adapter", False):
        if base_weights_path is None:
            raise ValueError("base_weights_path is required when loading an adapter cartridge.")
        base_emb = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=base_weights_path,
            config_dict=meta["model_config"],
            strip_spaces=strip_spaces,
        )
        adapter_state = load_file(str(cdir / "adapter.safetensors"))
        rank = adapter_state["down.weight"].shape[0]
        adapted = ResidualBottleneckAdapter(base_emb.model, rank=rank)
        adapted.load_state_dict(adapter_state, strict=False)
        adapted.eval()
        embedder = PicoIntentEmbedder(
            model=adapted,
            sp_processor=base_emb.sp,
            strip_spaces=strip_spaces,
        )
    else:
        embedder = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=cdir / "weights.safetensors",
            config_dict=meta["model_config"],
            strip_spaces=strip_spaces,
        )

    guards = _deserialize_guards(rp.get("guards", []))
    if extra_guards:
        guards.extend(extra_guards)

    router = System1System2Router(
        embedder=embedder,
        s1_profiles=meta["s1_profiles"],
        s2_boundary_examples=meta["s2_boundary_examples"],
        guards=guards,
        wb=rp["wb"],
        tau_abs=rp["tau_abs"],
        s2_margin=rp["s2_margin"],
    )
    return router, meta
