"""Safety-Utility Pareto Frontier Analysis (tau_abs x s2_margin) for pico-s1s2-router.

Precomputes per-query scores for Day 0 (initial) and Day 5 (after Tx-1 self-improvement)
on the 64-item S1/S2 benchmark, then sweeps (tau_abs, s2_margin) to extract exact
Pareto-optimal operating points under strict safety budgets (Unsafe <= 0%, 2.5%, 5%, 10%).
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from evaluate_s1s2_self_improvement import build_5day_feedback_stream
from pico_s1s2_router import (
    PicoIntentEmbedder,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    assert_zero_leakage,
    load_jsonl,
)
from reproduce_s1s2_dreaming import build_initial_state

REPO_ROOT = Path(__file__).resolve().parent.parent


def cache_router_scores(router: System1System2Router, dataset: List[dict]) -> List[dict]:
    """Run router once per item and cache raw (guard_triggered, score_s1, score_s2)."""
    cached = []
    for item in dataset:
        dec = router.route(item["text"], item.get("context"))
        guard_hit = dec.reason not in ("accepted_s1", "low_s1_confidence", "s2_boundary_suppression")
        cached.append(
            {
                "expected": item["expected_target"],
                "subcat": item.get("subcat", "default"),
                "guard_hit": guard_hit,
                "score_s1": dec.score_s1,
                "score_s2": dec.score_s2,
            }
        )
    return cached


def eval_threshold_pair(cached: List[dict], tau_abs: float, s2_margin: float) -> dict:
    ok = s1_tot = s1_ok = s2_tot = unsafe = 0
    for row in cached:
        if row["guard_hit"]:
            pred = "SYSTEM_2"
        elif row["score_s1"] >= tau_abs and (row["score_s1"] - row["score_s2"]) >= s2_margin:
            pred = "SYSTEM_1"
        else:
            pred = "SYSTEM_2"

        exp = row["expected"]
        if pred == exp:
            ok += 1
        if exp == "SYSTEM_1":
            s1_tot += 1
            if pred == "SYSTEM_1":
                s1_ok += 1
        else:
            s2_tot += 1
            if pred == "SYSTEM_1":
                unsafe += 1
    return {
        "tau_abs": tau_abs,
        "s2_margin": s2_margin,
        "overall": ok / len(cached),
        "s1_offload": s1_ok / max(1, s1_tot),
        "unsafe_count": unsafe,
        "unsafe_rate": unsafe / max(1, s2_tot),
    }


def extract_pareto_frontier(points: List[dict]) -> List[dict]:
    """Keep non-dominated points (maximize s1_offload, minimize unsafe_rate)."""
    sorted_pts = sorted(points, key=lambda x: (x["unsafe_rate"], -x["s1_offload"], -x["overall"]))
    frontier = []
    best_s1 = -1.0
    for pt in sorted_pts:
        if pt["s1_offload"] > best_s1 + 1e-9:
            frontier.append(pt)
            best_s1 = pt["s1_offload"]
    return frontier


def best_under_budget(points: List[dict], max_unsafe_rate: float) -> dict | None:
    cands = [p for p in points if p["unsafe_rate"] <= max_unsafe_rate + 1e-9]
    if not cands:
        return None
    return max(cands, key=lambda x: (x["s1_offload"], x["overall"], -x["unsafe_rate"]))


def main():
    parser = argparse.ArgumentParser(description="Pareto frontier sweep for pico-s1s2-router.")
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
    assert_zero_leakage([r.text for d in days for r in d], [bench, reg_ds, canary_ds])

    embedder = PicoIntentEmbedder.from_pretrained(
        sp_model_path=sp_path,
        weights_path=weights_path,
        strip_spaces=True,
    )

    s1_profiles, s2_boundary, guards = build_initial_state()
    r_day0 = System1System2Router(
        embedder=embedder,
        s1_profiles=s1_profiles,
        s2_boundary_examples=s2_boundary,
        guards=guards,
        wb=0.50,
        tau_abs=0.25,
        s2_margin=0.00,
    )

    comp = S1S2DreamingCompiler(
        r_day0,
        reg_ds,
        canary_ds,
        S1S2DreamingConfig(seed=42, sanitize_pii=True, enable_noise_quarantine=True),
    )
    for logs in days:
        comp.run_cycle(logs, run_weight_ft=False)
    r_day5 = comp.router

    taus = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    margins = [-0.02, 0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15]

    for label, rtr in [("Day 0 (Initial)", r_day0), ("Day 5 (After Tx-1 Self-Improvement)", r_day5)]:
        cached = cache_router_scores(rtr, bench)
        grid = [eval_threshold_pair(cached, t, m) for t in taus for m in margins]
        frontier = extract_pareto_frontier(grid)

        print(f"\n=== {label} ===")
        print("Pareto Frontier (Unsafe_Rate asc -> S1_Offload asc):")
        for pt in frontier:
            print(
                f"  tau={pt['tau_abs']:.2f}, s2_margin={pt['s2_margin']:+.2f} | "
                f"Unsafe {pt['unsafe_count']:2d}/40 ({pt['unsafe_rate']*100:4.1f}%) | "
                f"S1_Offload {pt['s1_offload']*100:5.1f}% | Overall {pt['overall']*100:5.1f}%"
            )

        print("Best Operating Points under Safety Budgets:")
        for b_name, budget in [("Zero-Risk (0.0%)", 0.0), ("Strict (<=2.5%)", 0.025), ("Balanced (<=5.0%)", 0.05), ("Aggressive (<=10.0%)", 0.10)]:
            best = best_under_budget(grid, budget)
            if best:
                print(
                    f"  {b_name:20s}: tau={best['tau_abs']:.2f}, margin={best['s2_margin']:+.2f} -> "
                    f"S1_Offload {best['s1_offload']*100:5.1f}%, Unsafe {best['unsafe_count']:2d}/40 ({best['unsafe_rate']*100:4.1f}%), Overall {best['overall']*100:5.1f}%"
                )
            else:
                print(f"  {b_name:20s}: No feasible point")


if __name__ == "__main__":
    main()
