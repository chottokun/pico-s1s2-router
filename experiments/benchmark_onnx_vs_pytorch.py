"""Benchmark PyTorch vs ONNX Runtime FP32 latency and accuracy parity."""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluate_s1s2_self_improvement import build_5day_feedback_stream
from pico_s1s2_router import (
    OnnxPicoIntentEmbedder,
    PicoIntentEmbedder,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    evaluate_s1s2_router,
    export_pico_intent_onnx_fp32,
    load_jsonl,
)
from reproduce_s1s2_dreaming import build_initial_state

REPO_ROOT = Path(__file__).resolve().parent.parent


def measure_embed_latency(emb, texts, rounds: int = 3):
    # Warmup
    for t in texts[:5]:
        emb.encode_numpy([t])
    lat = []
    for _ in range(rounds):
        for t in texts:
            t0 = time.perf_counter()
            emb.encode_numpy([t])
            lat.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(lat, 50)), float(np.percentile(lat, 95))


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime FP32.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", "./models")),
    )
    args = parser.parse_args()

    sp_path = args.model_dir / "atto_ja_sp.model"
    weights_path = args.model_dir / "atto_ja_embed.safetensors"
    if not sp_path.exists():
        sp_path = args.model_dir / "pico_intent_ja_sp.model"
        weights_path = args.model_dir / "pico_intent_ja_90.safetensors"

    bench = load_jsonl(REPO_ROOT / "data/eval_s1s2_benchmark.jsonl")
    reg_ds = load_jsonl(REPO_ROOT / "data/eval_s1s2_regression.jsonl")
    canary_ds = load_jsonl(REPO_ROOT / "data/eval_s1s2_canary.jsonl")
    days = build_5day_feedback_stream()

    pt_emb = PicoIntentEmbedder.from_pretrained(sp_path, weights_path, strip_spaces=True)

    with tempfile.TemporaryDirectory() as tmpd:
        onnx_path = export_pico_intent_onnx_fp32(pt_emb, Path(tmpd) / "pico_intent_ja_90_general_fp32.onnx")
        ort_emb = OnnxPicoIntentEmbedder.from_pretrained(onnx_path, sp_path, strip_spaces=True, intra_op_threads=1)

        texts = [item["text"] for item in bench]
        v_pt = pt_emb.encode_numpy(texts)
        v_ort = ort_emb.encode_numpy(texts)
        cos_sim = float((v_pt * v_ort).sum(axis=1).mean())
        max_diff = float(np.abs(v_pt - v_ort).max())

        emb_pt_p50, emb_pt_p95 = measure_embed_latency(pt_emb, texts)
        emb_ort_p50, emb_ort_p95 = measure_embed_latency(ort_emb, texts)

        # Build Day 5 Pareto-optimal routers (tau_abs=0.15, s2_margin=0.12)
        s1_profiles, s2_boundary, guards = build_initial_state()
        r0 = System1System2Router(
            embedder=pt_emb,
            s1_profiles=s1_profiles,
            s2_boundary_examples=s2_boundary,
            guards=guards,
            wb=0.50,
            tau_abs=0.15,
            s2_margin=0.12,
        )
        comp = S1S2DreamingCompiler(
            r0,
            reg_ds,
            canary_ds,
            S1S2DreamingConfig(seed=42, sanitize_pii=True, enable_noise_quarantine=True),
        )
        for logs in days:
            comp.run_cycle(logs, run_weight_ft=False)

        r_pt = System1System2Router(
            embedder=pt_emb,
            s1_profiles=comp.router.s1_profiles,
            s2_boundary_examples=comp.router.s2_boundary_examples,
            guards=guards,
            wb=0.50,
            tau_abs=0.15,
            s2_margin=0.12,
        )
        r_ort = System1System2Router(
            embedder=ort_emb,
            s1_profiles=comp.router.s1_profiles,
            s2_boundary_examples=comp.router.s2_boundary_examples,
            guards=guards,
            wb=0.50,
            tau_abs=0.15,
            s2_margin=0.12,
        )

        res_pt = evaluate_s1s2_router(r_pt, bench)
        res_ort = evaluate_s1s2_router(r_ort, bench)

        print(f"Embedding Parity: mean_cos={cos_sim:.6f}, max_abs_diff={max_diff:.2e}")
        print(f"Embedder Latency (batch=1): PyTorch p50={emb_pt_p50:.2f}ms (p95={emb_pt_p95:.2f}ms) | ONNX FP32 p50={emb_ort_p50:.2f}ms (p95={emb_ort_p95:.2f}ms)")
        print(f"End-to-End Router PyTorch : Overall {res_pt['overall']*100:.1f}%, S1_Offload {res_pt['s1_recall']*100:.1f}%, Unsafe {res_pt['unsafe_offload_rate']*100:.1f}%, p50={res_pt['latency_p50_ms']:.2f}ms (p95={res_pt['latency_p95_ms']:.2f}ms)")
        print(f"End-to-End Router ONNX FP32: Overall {res_ort['overall']*100:.1f}%, S1_Offload {res_ort['s1_recall']*100:.1f}%, Unsafe {res_ort['unsafe_offload_rate']*100:.1f}%, p50={res_ort['latency_p50_ms']:.2f}ms (p95={res_ort['latency_p95_ms']:.2f}ms)")


if __name__ == "__main__":
    main()
