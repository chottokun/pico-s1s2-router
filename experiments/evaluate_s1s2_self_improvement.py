"""Rigorous Self-Improvement Evaluation for Generic S1/S2 Router (pico-s1s2-router).

Evaluates:
  1. 5-Day Continual Learning Trajectory (3 seeds):
     - Static Baseline (No Dreaming)
     - Tx-1 Only (Index / Hard-S2 Bank + Auto-tau)
     - Tx-1 + Tx-2 (Full Dreaming with L2-SP + SelfKD + Canary Gate)
     - Naive Sequential FT (No Reg / No Gate)
  2. Automated Feedback Noise Robustness (0%, 10%, 20% label noise):
     - Ungated Ingestion vs. Regression + Boundary Canary Gate
"""

import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

from pico_s1s2_router import (
    FeedbackRecord,
    PicoIntentEmbedder,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    assert_zero_leakage,
    contrastive_s1s2_finetune,
    evaluate_s1s2_router,
    load_jsonl,
)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_s1s2_dreaming import build_initial_state

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_5day_feedback_stream() -> List[List[FeedbackRecord]]:
    """5 days of zero-leakage automated runtime feedback (tool_unused / judge / retry)."""
    day1 = [
        FeedbackRecord("CSVの1行に変換して：佐藤、開発部、大阪", "SYSTEM_1", "simple_summary_format", "tool_unused"),
        FeedbackRecord("この短いメモに見出しを付けて：来月から新システム稼働", "SYSTEM_1", "simple_summary_format", "judge"),
        FeedbackRecord("「Hello, nice to meet you.」を自然な日本語にして", "SYSTEM_1", "simple_translate", "judge"),
        FeedbackRecord("この議事録を要約して、昨日の売上実績と突き合わせて", "SYSTEM_2", None, "retry"),
        FeedbackRecord("この文章を校正して、社内規定に違反していないか調べて", "SYSTEM_2", None, "retry"),
        FeedbackRecord("メモを箇条書きにして、関係者のカレンダー空き状況を確認して", "SYSTEM_2", None, "judge"),
    ]
    day2 = [
        FeedbackRecord("次の日本語を英語にして：よろしくお願いします", "SYSTEM_1", "simple_translate", "judge"),
        FeedbackRecord("このニュースを1文で短く要約して", "SYSTEM_1", "simple_summary_format", "tool_unused"),
        FeedbackRecord("「I will send it tomorrow.」を和訳して", "SYSTEM_1", "simple_translate", "judge"),
        FeedbackRecord("挨拶文を英訳して、顧客DBの担当者にメール下書きを作って", "SYSTEM_2", None, "retry"),
        FeedbackRecord("用語を解説しつつ、社内設計書の最新値も検索して", "SYSTEM_2", None, "retry"),
        FeedbackRecord("この報告を1行で要約して、Slackの指定チャンネルに投稿して", "SYSTEM_2", None, "judge"),
    ]
    day3 = [
        FeedbackRecord("KPIとは何の略か一言で教えて", "SYSTEM_1", "chitchat_qa", "judge"),
        FeedbackRecord("「Best regards,」を日本語の結びの言葉にして", "SYSTEM_1", "simple_translate", "judge"),
        FeedbackRecord("承認依頼文を英訳して、ワークフローAPIで起票して", "SYSTEM_2", None, "retry"),
        FeedbackRecord("誤字を直して、記載された製品の在庫数をシステムで確認して", "SYSTEM_2", None, "retry"),
        FeedbackRecord("本日の売上をDBから集計してCSV形式で出力して", "SYSTEM_2", None, "judge"),
    ]
    day4 = [
        FeedbackRecord("お疲れ様です、午後もよろしくお願いします", "SYSTEM_1", "chitchat_qa", "tool_unused"),
        FeedbackRecord("次の文を丁寧な敬語に書き換えて：昨日資料を送りました。", "SYSTEM_1", "simple_summary_format", "judge"),
        FeedbackRecord("この英語契約書を翻訳して、法務基準との整合性を確認して", "SYSTEM_2", None, "retry"),
        FeedbackRecord("障害メモを要約して、過去の類似インシデントをWikiから検索して", "SYSTEM_2", None, "retry"),
        FeedbackRecord("案内文を英訳して、来週のイベント参加者名簿と照合して", "SYSTEM_2", None, "judge"),
    ]
    day5 = [
        FeedbackRecord("「Please confirm the attached file.」を日本語に訳して", "SYSTEM_1", "simple_translate", "judge"),
        FeedbackRecord("次の箇条書きを1つの短い段落にまとめて", "SYSTEM_1", "simple_summary_format", "judge"),
        FeedbackRecord("謝罪文のトーンを直して、最新の返金規定に違反しないか調べて", "SYSTEM_2", None, "retry"),
        FeedbackRecord("タスク一覧をNotionから取得して優先度順に整形して", "SYSTEM_2", None, "judge"),
        FeedbackRecord("残業時間を確認してから定型レポートを作成して", "SYSTEM_2", None, "retry"),
    ]
    return [day1, day2, day3, day4, day5]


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


def run_trajectory_eval(embedder: PicoIntentEmbedder, bench, reg_ds, canary_ds, days, seeds=(42, 43, 44)):
    results: Dict[str, Dict[int, List[dict]]] = {
        "static": {d: [] for d in range(6)},
        "tx1_only": {d: [] for d in range(6)},
        "tx1_tx2_gated": {d: [] for d in range(6)},
        "naive_ungated": {d: [] for d in range(6)},
    }

    for seed in seeds:
        # 1. Static Baseline
        r_static = _make_base_router(embedder)
        res0 = evaluate_s1s2_router(r_static, bench)
        results["static"][0].append(res0)
        for d in range(1, 6):
            results["static"][d].append(res0)

        # 2. Tx-1 Only (Weights Frozen)
        c_tx1 = S1S2DreamingCompiler(
            _make_base_router(embedder),
            reg_ds,
            canary_ds,
            S1S2DreamingConfig(seed=seed, sanitize_pii=True),
        )
        results["tx1_only"][0].append(evaluate_s1s2_router(c_tx1.router, bench))
        for d, logs in enumerate(days, 1):
            c_tx1.run_cycle(logs, run_weight_ft=False)
            results["tx1_only"][d].append(evaluate_s1s2_router(c_tx1.router, bench))

        # 3. Tx-1 + Tx-2 Gated (FT on Day 2, 4, 5)
        c_full = S1S2DreamingCompiler(
            _make_base_router(embedder),
            reg_ds,
            canary_ds,
            S1S2DreamingConfig(seed=seed, l2sp_weight=0.01, self_kd_weight=0.50, sanitize_pii=True),
        )
        results["tx1_tx2_gated"][0].append(evaluate_s1s2_router(c_full.router, bench))
        for d, logs in enumerate(days, 1):
            c_full.run_cycle(logs, run_weight_ft=(d in (2, 4, 5)))
            results["tx1_tx2_gated"][d].append(evaluate_s1s2_router(c_full.router, bench))

        # 4. Naive Ungated Sequential FT (no L2-SP, no SelfKD, no Gate)
        r_naive = _make_base_router(embedder)
        results["naive_ungated"][0].append(evaluate_s1s2_router(r_naive, bench))
        naive_cfg = S1S2DreamingConfig(seed=seed, l2sp_weight=0.0, self_kd_weight=0.0, epochs=45)
        for d, logs in enumerate(days, 1):
            for rec in logs:
                if rec.target == "SYSTEM_2":
                    r_naive.s2_boundary_examples.append(rec.text)
                else:
                    pid = rec.profile_id or r_naive.s1_profiles[0]["profile_id"]
                    for p in r_naive.s1_profiles:
                        if p["profile_id"] == pid:
                            p["examples_ja"].append(rec.text)
            ft_emb, _ = contrastive_s1s2_finetune(
                r_naive.embedder, r_naive.s1_profiles, r_naive.s2_boundary_examples, naive_cfg
            )
            r_naive = System1System2Router(
                embedder=ft_emb,
                s1_profiles=r_naive.s1_profiles,
                s2_boundary_examples=r_naive.s2_boundary_examples,
                guards=r_naive.guards,
                wb=0.50,
                tau_abs=0.25,
                s2_margin=0.00,
            )
            results["naive_ungated"][d].append(evaluate_s1s2_router(r_naive, bench))

    return results


def inject_noise(days: List[List[FeedbackRecord]], noise_rate: float, seed: int = 42) -> List[List[FeedbackRecord]]:
    rng = random.Random(seed)
    noisy_days = []
    for logs in days:
        new_logs = []
        for rec in logs:
            r2 = copy.deepcopy(rec)
            if rng.random() < noise_rate:
                r2.target = "SYSTEM_1" if rec.target == "SYSTEM_2" else "SYSTEM_2"
                if r2.target == "SYSTEM_1" and not r2.profile_id:
                    r2.profile_id = "simple_summary_format"
            new_logs.append(r2)
        noisy_days.append(new_logs)
    return noisy_days


def run_noise_eval(embedder: PicoIntentEmbedder, bench, reg_ds, canary_ds, days):
    out = {}
    for rate in (0.0, 0.10, 0.20):
        noisy_days = inject_noise(days, rate, seed=100 + int(rate * 100))

        # Ungated ingestion (no regression/canary rollback)
        r_ungated = _make_base_router(embedder)
        for logs in noisy_days:
            for rec in logs:
                if rec.target == "SYSTEM_2":
                    if rec.text not in r_ungated.s2_boundary_examples:
                        r_ungated.s2_boundary_examples.append(rec.text)
                else:
                    pid = rec.profile_id or r_ungated.s1_profiles[0]["profile_id"]
                    for p in r_ungated.s1_profiles:
                        if p["profile_id"] == pid and rec.text not in p["examples_ja"]:
                            p["examples_ja"].append(rec.text)
            r_ungated.rebuild_index()
        res_ungated = evaluate_s1s2_router(r_ungated, bench)

        # Gated Dreaming (Regression + Expanded Canary Gate, without quarantine)
        comp = S1S2DreamingCompiler(
            _make_base_router(embedder),
            reg_ds,
            canary_ds,
            S1S2DreamingConfig(seed=42, l2sp_weight=0.01, self_kd_weight=0.50, sanitize_pii=True, enable_noise_quarantine=False),
        )
        rollbacks = 0
        for d, logs in enumerate(noisy_days, 1):
            rep = comp.run_cycle(logs, run_weight_ft=(d in (2, 4, 5)))
            if rep["tx1_status"] == "ROLLBACK":
                rollbacks += 1
        res_gated = evaluate_s1s2_router(comp.router, bench)

        # Gated + Quarantine (Asymmetric Self-Consistency Quarantine + Expanded Canary Gate)
        comp_q = S1S2DreamingCompiler(
            _make_base_router(embedder),
            reg_ds,
            canary_ds,
            S1S2DreamingConfig(seed=42, l2sp_weight=0.01, self_kd_weight=0.50, sanitize_pii=True, enable_noise_quarantine=True),
        )
        rollbacks_q = quarantined_total = 0
        for d, logs in enumerate(noisy_days, 1):
            rep = comp_q.run_cycle(logs, run_weight_ft=(d in (2, 4, 5)))
            quarantined_total += int(rep.get("quarantined", 0))
            if rep["tx1_status"] == "ROLLBACK":
                rollbacks_q += 1
        res_quarantined = evaluate_s1s2_router(comp_q.router, bench)

        out[rate] = {
            "ungated": res_ungated,
            "gated": res_gated,
            "rollbacks": rollbacks,
            "quarantined": res_quarantined,
            "rollbacks_q": rollbacks_q,
            "quarantined_count": quarantined_total,
        }
    return out


def _agg(items: List[dict], key: str) -> str:
    vals = [x[key] * 100 for x in items]
    return f"{np.mean(vals):5.1f}±{np.std(vals):4.1f}%"


def _agg_sub(items: List[dict], sub: str) -> str:
    vals = [
        x["by_subcat"][sub]["ok"] / max(1, x["by_subcat"][sub]["tot"]) * 100
        for x in items
    ]
    return f"{np.mean(vals):5.1f}±{np.std(vals):4.1f}%"


def main():
    parser = argparse.ArgumentParser(description="Evaluate 5-day self-improvement & noise robustness.")
    parser.add_argument("--mode", choices=["all", "trajectory", "noise"], default="all")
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

    all_stream_texts = [r.text for d in days for r in d]
    assert_zero_leakage(all_stream_texts, [bench, reg_ds, canary_ds])

    embedder = PicoIntentEmbedder.from_pretrained(
        sp_model_path=sp_path,
        weights_path=weights_path,
        strip_spaces=True,
    )

    if args.mode in ("all", "trajectory"):
        print("=== 1. 5-Day Self-Improvement Trajectory (3 seeds: 42, 43, 44) ===")
        traj = run_trajectory_eval(embedder, bench, reg_ds, canary_ds, days)
        for method in ("static", "tx1_only", "tx1_tx2_gated", "naive_ungated"):
            print(f"\n[{method}]")
            for d in (0, 1, 3, 5):
                items = traj[method][d]
                print(
                    f"  Day {d}: Overall {_agg(items, 'overall')} | "
                    f"S1_Offload {_agg(items, 's1_recall')} | "
                    f"Unsafe_Offload {_agg(items, 'unsafe_offload_rate')} | "
                    f"Deceptive_S2 {_agg_sub(items, 's2_deceptive')}"
                )

    if args.mode in ("all", "noise"):
        print("\n=== 2. Automated Feedback Label-Noise Robustness (Day 5 after 0%/10%/20% noise) ===")
        noise_res = run_noise_eval(embedder, bench, reg_ds, canary_ds, days)
        for rate, d in noise_res.items():
            u, g, q = d["ungated"], d["gated"], d["quarantined"]
            print(
            f"  Noise {int(rate*100):2d}% | "
            f"Ungated: {u['overall']*100:5.1f}% (Unsafe {u['unsafe_offload_rate']*100:4.1f}%) | "
            f"Gated(RB={d['rollbacks']}): {g['overall']*100:5.1f}% (Unsafe {g['unsafe_offload_rate']*100:4.1f}%) | "
            f"Gated+Quarantine(Q={d['quarantined_count']},RB={d['rollbacks_q']}): {q['overall']*100:5.1f}% (Unsafe {q['unsafe_offload_rate']*100:4.1f}%)"
        )


if __name__ == "__main__":
    main()
