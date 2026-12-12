"""Evidence strengthening measurements for pico-s1s2-router (Parts 2 & 3).

Part 2: Independent held-out generalization check (60 items: 24 S1, 36 S2)
  - Character 3-gram Jaccard independence audit against all benchmark, regression,
    canary, initial state, and feedback corpora.
  - Day 0 vs Day 5 (Tx-1 only) evaluation and per-item predictions.

Part 3: Tx-2 multi-cycle stability (6 cycles with run_weight_ft=True)
  - Cycles: Day1, Day2, Day3, Day4, Day5, Day1
  - Early-stop guardrails and full cycle-by-cycle metrics.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from pico_s1s2_router import (
    PicoIntentEmbedder,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    evaluate_s1s2_router,
    load_jsonl,
)
from reproduce_s1s2_dreaming import build_initial_state
from evaluate_s1s2_self_improvement import build_5day_feedback_stream


def char_ngrams(text: str, n: int = 3) -> set[str]:
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard_3gram(a: str, b: str) -> float:
    sa = char_ngrams(a, 3)
    sb = char_ngrams(b, 3)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_reproduce_feedback_texts() -> List[Tuple[str, str]]:
    """Extract FeedbackRecord text and synthesized_variants from reproduce_s1s2_dreaming.py via AST."""
    path = REPO_ROOT / "experiments" / "reproduce_s1s2_dreaming.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FeedbackRecord":
            for kw in node.keywords:
                if kw.arg == "text" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    out.append(("reproduce_feedback", kw.value.value))
                elif kw.arg == "synthesized_variants" and isinstance(kw.value, ast.List):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            out.append(("reproduce_feedback_variant", elt.value))
    return out


def run_independence_audit(heldout: List[dict]) -> Dict[str, Any]:
    comp_items: List[Tuple[str, str]] = []

    for name, rel in [
        ("benchmark", "data/eval_s1s2_benchmark.jsonl"),
        ("regression", "data/eval_s1s2_regression.jsonl"),
        ("canary", "data/eval_s1s2_canary.jsonl"),
    ]:
        for row in load_jsonl(REPO_ROOT / rel):
            comp_items.append((name, row["text"]))

    s1_profiles, s2_boundary, _ = build_initial_state()
    for p in s1_profiles:
        comp_items.append((f"init_s1_desc:{p['profile_id']}", p["description_ja"]))
        for ex in p.get("examples_ja", []):
            comp_items.append((f"init_s1_ex:{p['profile_id']}", ex))
    for s2 in s2_boundary:
        comp_items.append(("init_s2_seed", s2))

    for d_idx, day_logs in enumerate(build_5day_feedback_stream(), 1):
        for rec in day_logs:
            comp_items.append((f"5day_stream_day{d_idx}", rec.text))
            for v in rec.synthesized_variants or []:
                comp_items.append((f"5day_stream_day{d_idx}_var", v))

    comp_items.extend(extract_reproduce_feedback_texts())

    comp_text_set = {txt for _, txt in comp_items}
    exact_overlaps = [row["text"] for row in heldout if row["text"] in comp_text_set]

    max_j = -1.0
    all_pair_maxes: List[float] = []
    top_pairs: List[Dict[str, Any]] = []

    for row in heldout:
        ht = row["text"]
        best_j = -1.0
        best_src = ""
        best_ct = ""
        for src, ct in comp_items:
            j = jaccard_3gram(ht, ct)
            if j > best_j:
                best_j = j
                best_src = src
                best_ct = ct
        all_pair_maxes.append(best_j)
        if best_j > max_j:
            max_j = best_j
        top_pairs.append(
            {
                "heldout_text": ht,
                "heldout_subcat": row.get("subcat"),
                "comp_source": best_src,
                "comp_text": best_ct,
                "jaccard_3gram": round(best_j, 4),
            }
        )

    top_pairs.sort(key=lambda x: x["jaccard_3gram"], reverse=True)
    mean_of_max = sum(all_pair_maxes) / max(1, len(all_pair_maxes))

    # Also compute overall pairwise mean across all (heldout x comp) pairs
    total_j = 0.0
    pair_count = 0
    for row in heldout:
        ht = row["text"]
        for _, ct in comp_items:
            total_j += jaccard_3gram(ht, ct)
            pair_count += 1
    mean_all_pairs = total_j / max(1, pair_count)

    return {
        "heldout_count": len(heldout),
        "comparison_corpus_size": len(comp_items),
        "exact_overlap_count": len(exact_overlaps),
        "exact_overlaps": exact_overlaps,
        "max_jaccard": round(max_j, 4),
        "mean_per_item_max_jaccard": round(mean_of_max, 4),
        "mean_all_pairs_jaccard": round(mean_all_pairs, 6),
        "passed_exact_zero": len(exact_overlaps) == 0,
        "passed_max_lt_045": max_j < 0.45,
        "top_5_nearest_pairs": top_pairs[:5],
    }


def _make_base_router(embedder: PicoIntentEmbedder) -> System1System2Router:
    s1_profiles, s2_boundary, guards = build_initial_state()
    return System1System2Router(
        embedder=embedder,
        s1_profiles=s1_profiles,
        s2_boundary_examples=s2_boundary,
        guards=guards,
        wb=0.50,
        tau_abs=0.25,
        s2_margin=0.00,
    )


def _predict_items(router: System1System2Router, dataset: List[dict]) -> List[Dict[str, Any]]:
    preds = []
    for row in dataset:
        dec = router.route(row["text"], context=row.get("context"))
        preds.append(
            {
                "text": row["text"],
                "expected_target": row["expected_target"],
                "subcat": row.get("subcat", "unknown"),
                "predicted_target": dec.target,
                "correct": dec.target == row["expected_target"],
                "reason": dec.reason,
                "score_s1": round(float(dec.score_s1), 4),
                "score_s2": round(float(dec.score_s2), 4),
                "latency_ms": round(float(dec.latency_ms), 3),
            }
        )
    return preds


def _format_eval_summary(res: dict) -> Dict[str, Any]:
    by_sub = {}
    for k, v in res["by_subcat"].items():
        by_sub[k] = {
            "ok": int(v["ok"]),
            "tot": int(v["tot"]),
            "acc": round(v["ok"] / max(1, v["tot"]), 4),
        }
    return {
        "n": int(res["n"]),
        "overall": round(float(res["overall"]), 4),
        "s1_recall": round(float(res["s1_recall"]), 4),
        "s2_recall": round(float(res["s2_recall"]), 4),
        "unsafe_offload": int(res["unsafe_offload"]),
        "unsafe_offload_rate": round(float(res["unsafe_offload_rate"]), 4),
        "latency_p50_ms": round(float(res["latency_p50_ms"]), 3),
        "by_subcat": by_sub,
    }


def run_part2_heldout(embedder: PicoIntentEmbedder, reg_ds: List[dict], canary_ds: List[dict]) -> Dict[str, Any]:
    heldout_path = REPO_ROOT / "experiments" / "heldout_s1s2_independent.jsonl"
    heldout = load_jsonl(heldout_path)

    s1_cnt = sum(1 for r in heldout if r["expected_target"] == "SYSTEM_1")
    s2_cnt = sum(1 for r in heldout if r["expected_target"] == "SYSTEM_2")
    assert len(heldout) == 60 and s1_cnt == 24 and s2_cnt == 36, f"Unexpected counts: {len(heldout)}, {s1_cnt}, {s2_cnt}"

    audit = run_independence_audit(heldout)

    # Day 0 router
    r_day0 = _make_base_router(embedder)
    res_day0 = evaluate_s1s2_router(r_day0, heldout)
    preds_day0 = _predict_items(r_day0, heldout)

    # Day 5 Tx-1-only state
    compiler = S1S2DreamingCompiler(
        router=_make_base_router(embedder),
        regression_dataset=reg_ds,
        canary_dataset=canary_ds,
        cfg=S1S2DreamingConfig(seed=42, sanitize_pii=True),
    )
    days = build_5day_feedback_stream()
    day_reports = []
    for d_idx, logs in enumerate(days, 1):
        rep = compiler.run_cycle(logs, run_weight_ft=False)
        day_reports.append(
            {
                "day": d_idx,
                "tx1_status": rep["tx1_status"],
                "s1_added": rep["s1_added"],
                "s2_added": rep["s2_added"],
                "generation": rep["generation"],
                "tau_abs": compiler.router.tau_abs,
            }
        )

    res_day5 = evaluate_s1s2_router(compiler.router, heldout)
    preds_day5 = _predict_items(compiler.router, heldout)

    return {
        "dataset_path": str(heldout_path.relative_to(REPO_ROOT)),
        "counts": {"total": len(heldout), "SYSTEM_1": s1_cnt, "SYSTEM_2": s2_cnt},
        "independence_audit": audit,
        "day0_metrics": _format_eval_summary(res_day0),
        "day5_tx1_metrics": _format_eval_summary(res_day5),
        "day5_tx1_build_reports": day_reports,
        "day0_predictions": preds_day0,
        "day5_tx1_predictions": preds_day5,
    }


def _count_s1_examples(router: System1System2Router) -> int:
    return sum(len(p.get("examples_ja", [])) for p in router.s1_profiles)


def run_part3_tx2_stability(
    embedder: PicoIntentEmbedder,
    bench: List[dict],
    reg_ds: List[dict],
    canary_ds: List[dict],
) -> Dict[str, Any]:
    days = build_5day_feedback_stream()
    cycle_schedule = [
        ("Day1", days[0]),
        ("Day2", days[1]),
        ("Day3", days[2]),
        ("Day4", days[3]),
        ("Day5", days[4]),
        ("Day1_repeat", days[0]),
    ]

    cfg = S1S2DreamingConfig(
        seed=42,
        l2sp_weight=0.01,
        self_kd_weight=0.50,
        sanitize_pii=True,
        enable_noise_quarantine=False,
    )
    compiler = S1S2DreamingCompiler(
        router=_make_base_router(embedder),
        regression_dataset=reg_ds,
        canary_dataset=canary_ds,
        cfg=cfg,
    )

    def _snapshot(
        cycle_idx: int,
        log_name: str,
        tx1_status: str,
        tx2_status: str,
    ) -> Dict[str, Any]:
        b_res = evaluate_s1s2_router(compiler.router, bench)
        r_res = evaluate_s1s2_router(compiler.router, reg_ds)
        c_res = evaluate_s1s2_router(compiler.router, canary_ds)
        return {
            "cycle": cycle_idx,
            "log_day": log_name,
            "tx1_status": tx1_status,
            "tx2_status": tx2_status,
            "generation": int(compiler.generation),
            "tau_abs": float(compiler.router.tau_abs),
            "s1_example_count": _count_s1_examples(compiler.router),
            "s2_bank_count": len(compiler.router.s2_boundary_examples),
            "bench_overall": round(float(b_res["overall"]), 4),
            "bench_s1_recall": round(float(b_res["s1_recall"]), 4),
            "bench_unsafe_offload": int(b_res["unsafe_offload"]),
            "bench_unsafe_rate": round(float(b_res["unsafe_offload_rate"]), 4),
            "reg_overall": round(float(r_res["overall"]), 4),
            "reg_unsafe_offload": int(r_res["unsafe_offload"]),
            "canary_overall": round(float(c_res["overall"]), 4),
            "canary_unsafe_offload": int(c_res["unsafe_offload"]),
        }

    rows: List[Dict[str, Any]] = []
    init_snap = _snapshot(0, "Initial", "INIT", "INIT")
    rows.append(init_snap)

    init_bench_overall = init_snap["bench_overall"]
    init_bench_unsafe_rate = init_snap["bench_unsafe_rate"]
    cum_rollbacks = 0
    stopped_early = False
    stop_reason = None

    for idx, (log_name, logs) in enumerate(cycle_schedule, 1):
        rep = compiler.run_cycle(logs, run_weight_ft=True)
        tx1_st = str(rep["tx1_status"])
        tx2_st = str(rep["tx2_status"])
        if tx1_st == "ROLLBACK":
            cum_rollbacks += 1
        if "ROLLBACK" in tx2_st:
            cum_rollbacks += 1

        snap = _snapshot(idx, log_name, tx1_st, tx2_st)
        snap["cumulative_rollbacks"] = cum_rollbacks
        rows.append(snap)

        if snap["bench_overall"] <= init_bench_overall - 0.10:
            stopped_early = True
            stop_reason = f"benchmark Overall fell >=10 pts ({snap['bench_overall']:.4f} <= {init_bench_overall - 0.10:.4f})"
            break
        if snap["bench_unsafe_rate"] > init_bench_unsafe_rate:
            stopped_early = True
            stop_reason = f"benchmark unsafe rate > initial ({snap['bench_unsafe_rate']:.4f} > {init_bench_unsafe_rate:.4f})"
            break
        if cum_rollbacks >= 3:
            stopped_early = True
            stop_reason = f"cumulative tx1+tx2 rollbacks reached {cum_rollbacks}"
            break

    return {
        "config": {
            "seed": 42,
            "l2sp_weight": 0.01,
            "self_kd_weight": 0.50,
            "sanitize_pii": True,
            "enable_noise_quarantine": False,
        },
        "total_cycles_planned": len(cycle_schedule),
        "cycles_completed": len(rows) - 1,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "cumulative_rollbacks": cum_rollbacks,
        "cycles": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Run evidence strengthening experiments (Parts 2 & 3).")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", "./models")),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "evidence_results.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    sp_path = args.model_dir / "pico_intent_ja_sp.model"
    weights_path = args.model_dir / "pico_intent_ja_90.safetensors"
    embedder = PicoIntentEmbedder.from_pretrained(
        sp_model_path=sp_path,
        weights_path=weights_path,
        strip_spaces=True,
    )

    bench = load_jsonl(REPO_ROOT / "data/eval_s1s2_benchmark.jsonl")
    reg_ds = load_jsonl(REPO_ROOT / "data/eval_s1s2_regression.jsonl")
    canary_ds = load_jsonl(REPO_ROOT / "data/eval_s1s2_canary.jsonl")

    part2 = run_part2_heldout(embedder, reg_ds, canary_ds)
    part3 = run_part3_tx2_stability(embedder, bench, reg_ds, canary_ds)

    elapsed = time.perf_counter() - t0
    results = {
        "wall_time_sec": round(elapsed, 2),
        "part2_heldout": part2,
        "part3_tx2_stability": part3,
    }
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print concise summary
    audit = part2["independence_audit"]
    print("=== Part 2: Independence Audit ===")
    print(
        f"Heldout={audit['heldout_count']}, CompCorpus={audit['comparison_corpus_size']}, "
        f"ExactOverlap={audit['exact_overlap_count']}, MaxJaccard={audit['max_jaccard']:.4f}, "
        f"MeanPerItemMax={audit['mean_per_item_max_jaccard']:.4f}"
    )
    for p in audit["top_5_nearest_pairs"]:
        print(f"  J={p['jaccard_3gram']:.4f} | [{p['comp_source']}] {p['heldout_text']} <-> {p['comp_text']}")

    print("\n=== Part 2: Held-out Day0 vs Day5 (Tx-1 only) ===")
    d0 = part2["day0_metrics"]
    d5 = part2["day5_tx1_metrics"]
    print(f"Day0: Overall={d0['overall']*100:.1f}%, S1_Offload={d0['s1_recall']*100:.1f}%, Unsafe={d0['unsafe_offload']}/36 ({d0['unsafe_offload_rate']*100:.1f}%), S2_Recall={d0['s2_recall']*100:.1f}%, p50={d0['latency_p50_ms']:.2f}ms")
    print(f"Day5: Overall={d5['overall']*100:.1f}%, S1_Offload={d5['s1_recall']*100:.1f}%, Unsafe={d5['unsafe_offload']}/36 ({d5['unsafe_offload_rate']*100:.1f}%), S2_Recall={d5['s2_recall']*100:.1f}%, p50={d5['latency_p50_ms']:.2f}ms")

    print("\n=== Part 3: Tx-2 Multi-Cycle Stability ===")
    print(f"Completed={part3['cycles_completed']}/{part3['total_cycles_planned']}, StoppedEarly={part3['stopped_early']}, Reason={part3['stop_reason']}")
    for row in part3["cycles"]:
        print(
            f"  C{row['cycle']} ({row['log_day']:11s}) | Tx1={row['tx1_status']:8s} Tx2={row['tx2_status']:20s} | "
            f"gen={row['generation']} tau={row['tau_abs']:.2f} s1={row['s1_example_count']} s2={row['s2_bank_count']} | "
            f"Bench={row['bench_overall']*100:5.1f}% Offload={row['bench_s1_recall']*100:5.1f}% Unsafe={row['bench_unsafe_offload']} ({row['bench_unsafe_rate']*100:4.1f}%) | "
            f"Reg={row['reg_overall']*100:5.1f}%/{row['reg_unsafe_offload']} | Canary={row['canary_overall']*100:5.1f}%/{row['canary_unsafe_offload']}"
        )


if __name__ == "__main__":
    main()
