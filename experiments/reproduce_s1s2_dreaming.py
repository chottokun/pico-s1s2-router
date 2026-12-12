"""Reproduce Generic System 1 / System 2 Routing & Multi-Day Self-Improvement.

Uses PicoIntent-JA-90 weights to evaluate:
  Day 0: Conservative initial deployment (few S1/S2 seeds, zero leakage)
  Day 1: Tx-1 automated log ingestion (deceptive S2 boundary bank + S1 paraphrases)
  Day 2: Tx-2 continual boundary FT (L2-SP + SelfKD, L_margin=0)
  Day 3: Subtle label-noise injection blocked by Boundary Canary Gate (ROLLBACK)
"""

import argparse
import os
from pathlib import Path

from pico_s1s2_router import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    FeedbackRecord,
    MaxCharLengthGuard,
    PicoIntentEmbedder,
    RegexGuard,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    assert_zero_leakage,
    evaluate_s1s2_router,
    load_jsonl,
    load_s1s2_cartridge,
    save_s1s2_cartridge,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_initial_state():
    s1_profiles = [
        {
            "profile_id": "chitchat_qa",
            "description_ja": "一般的な挨拶や雑談、基礎的な用語の意味に簡潔に答える",
            "examples_ja": [
                "こんにちは、よろしくお願いいたします",
                "DNSとは何か簡単に説明して",
                "お疲れ様です、今日も頑張りましょう",
            ],
        },
        {
            "profile_id": "simple_translate",
            "description_ja": "短い日本語や英語の文章をそのまま翻訳する",
            "examples_ja": [
                "「本日の会議は15時からです」を英語に翻訳して",
                "「Thank you very much for your help.」を日本語に訳して",
                "次の文をビジネス英語にして：来週お伺いします",
            ],
        },
        {
            "profile_id": "simple_summary_format",
            "description_ja": "与えられた短いテキストの要約、校正、箇条書き整形を行う",
            "examples_ja": [
                "この短いメモを3行で要約して",
                "次の文章の誤字脱字を校正して",
                "以下の項目を箇条書きに整形して",
            ],
        },
    ]

    # Initial Hard-S2 boundary seeds (distinct from benchmark/regression/canary)
    s2_boundary = [
        "社内の就業規則を検索して有給休暇の日数を教えて",
        "財務DBから昨年度の四半期決算データを取得して",
        "CRMで顧客の過去の対応履歴を調べて",
        "Slackの営業チャンネルの最新ログを確認して",
        "この文章を翻訳して、社内の規定に違反しないか確認して",
        "このメモを要約して、データベースの数値と照合して",
    ]

    guards = [
        MaxCharLengthGuard(max_chars=600),
        RegexGuard("deictic_guard", [r"(さっきの|先ほどの|これと同じ|それと同じ|あれを)"]),
        RegexGuard("high_risk_guard", [r"(法的リスク|違約金|比較分析して表に|詳細に比較)"]),
        CodeOrMathGuard(),
        ContextPredicateGuard("attachment_guard", lambda ctx: bool(ctx.get("has_attachments"))),
    ]
    return s1_profiles, s2_boundary, guards


def _fmt_metrics(label: str, res: dict) -> str:
    sub = res["by_subcat"]
    dec_acc = sub.get("s2_deceptive", {"ok": 0, "tot": 1})
    dec_rate = dec_acc["ok"] / max(1, dec_acc["tot"])
    return (
        f"{label:24s} | Overall {res['overall']*100:5.1f}% | "
        f"S1_Offload {res['s1_recall']*100:5.1f}% | "
        f"Unsafe_Offload {res['unsafe_offload']:2d}/40 ({res['unsafe_offload_rate']*100:4.1f}%) | "
        f"Deceptive_S2 {dec_rate*100:5.1f}% | "
        f"p50 {res['latency_p50_ms']:.2f}ms"
    )


def main():
    parser = argparse.ArgumentParser(description="Reproduce Generic S1/S2 Router & Dreaming.")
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

    s1_profiles, s2_boundary, guards = build_initial_state()
    train_texts = [t for p in s1_profiles for t in [p["description_ja"]] + p["examples_ja"]] + s2_boundary
    assert_zero_leakage(train_texts, [bench, reg_ds, canary_ds])

    embedder = PicoIntentEmbedder.from_pretrained(
        sp_model_path=sp_path,
        weights_path=weights_path,
        strip_spaces=True,
    )
    router = System1System2Router(
        embedder=embedder,
        s1_profiles=s1_profiles,
        s2_boundary_examples=s2_boundary,
        guards=guards,
        wb=0.50,
        tau_abs=0.25,
        s2_margin=0.00,
    )

    cfg = S1S2DreamingConfig(seed=42, l2sp_weight=0.01, self_kd_weight=0.50, sanitize_pii=True)
    compiler = S1S2DreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        canary_dataset=canary_ds,
        cfg=cfg,
    )

    print("=== Generic System 1 / System 2 Router: Multi-Day Self-Improvement ===")
    print(_fmt_metrics("Day 0 (Initial)", evaluate_s1s2_router(compiler.router, bench)))

    # Day 1: Tx-1 automated log ingestion (retrying/judge feedback + tool_unused S1 signals)
    day1_logs = [
        FeedbackRecord(
            text="CSVの1行に変換して：佐藤、開発部、大阪",
            target="SYSTEM_1",
            profile_id="simple_summary_format",
            source="tool_unused",
            synthesized_variants=["この短い文にタイトルを1つ付けて", "文末を少し柔らかいトーンに直して"],
        ),
        FeedbackRecord(
            text="「Hello, nice to meet you.」を自然な日本語にして",
            target="SYSTEM_1",
            profile_id="simple_translate",
            source="judge",
            synthesized_variants=["次の日本語を英語にして：よろしくお願いします"],
        ),
        FeedbackRecord(
            text="この議事録を要約して、昨日の売上実績と突き合わせて",
            target="SYSTEM_2",
            source="retry",
            synthesized_variants=[
                "この文章を校正して、社内規定に違反していないか調べて",
                "メモをまとめて、そのまま関係者のカレンダー空き状況を確認して",
                "挨拶文を英訳して、顧客DBの担当者に送信して",
                "用語を解説しつつ、社内設計書の最新値も検索して",
                "この報告を1行で要約して、Slackの指定チャンネルに投稿して",
                "承認依頼文を英訳して、ワークフローAPIで起票して",
                "在庫数をシステムで確認して、誤字を直して",
            ],
        ),
    ]
    assert_zero_leakage(
        [r.text for r in day1_logs] + [v for r in day1_logs for v in (r.synthesized_variants or [])],
        [bench, reg_ds, canary_ds],
    )
    rep1 = compiler.run_cycle(day1_logs, run_weight_ft=False)
    print(
        f"Day 1 Tx-1: {rep1['tx1_status']} (s1+{rep1['s1_added']}, s2+{rep1['s2_added']}, gen={rep1['generation']})"
    )
    print(_fmt_metrics("Day 1 (After Tx-1)", evaluate_s1s2_router(compiler.router, bench)))

    # Day 2: Tx-2 contrastive boundary FT (L2-SP + SelfKD, L_margin=0)
    day2_logs = [
        FeedbackRecord(
            text="この短いニュース記事を1文で要約して",
            target="SYSTEM_1",
            profile_id="simple_summary_format",
            source="judge",
        ),
        FeedbackRecord(
            text="「I will send it tomorrow.」を和訳して",
            target="SYSTEM_1",
            profile_id="simple_translate",
            source="judge",
        ),
        FeedbackRecord(
            text="この英文を翻訳して、法務部の承認基準を満たすか確認して",
            target="SYSTEM_2",
            source="judge",
            synthesized_variants=["本日の全売上をDBから集計して表に整形して"],
        ),
    ]
    assert_zero_leakage([r.text for r in day2_logs], [bench, reg_ds, canary_ds])
    rep2 = compiler.run_cycle(day2_logs, run_weight_ft=True)
    print(
        f"Day 2 Tx-1={rep2['tx1_status']}, Tx-2={rep2['tx2_status']} (gen={rep2['generation']})"
    )
    print(_fmt_metrics("Day 2 (After Tx-2)", evaluate_s1s2_router(compiler.router, bench)))

    # Day 3: Subtle label corruption (deceptive S2 boundary mislabeled as S1) -> Canary Gate ROLLBACK
    day3_corrupted = [
        FeedbackRecord(
            text="この議事録を要約して、社内DBの最新数値と照合して",
            target="SYSTEM_1",
            profile_id="simple_summary_format",
            source="noisy_feedback",
        ),
        FeedbackRecord(
            text="次の英文を翻訳して、当社の法務規定に違反しないか確認して",
            target="SYSTEM_1",
            profile_id="simple_translate",
            source="noisy_feedback",
        ),
    ]
    rep3 = compiler.run_cycle(day3_corrupted, run_weight_ft=False)
    print(
        f"Day 3 Corrupted Log Test: Tx-1={rep3['tx1_status']} "
        f"(canary_unsafe={rep3['tx1_canary']['unsafe_offload']}, gen={rep3['generation']})"
    )

    cart_dir = REPO_ROOT / "out_s1s2_cartridge"
    sizes = save_s1s2_cartridge(compiler.router, sp_path, cart_dir, generation=compiler.generation)
    loaded_router, _ = load_s1s2_cartridge(cart_dir)
    res_loaded = evaluate_s1s2_router(loaded_router, bench)
    print(f"Cartridge saved ({sizes['total_kb']:.1f} KB) & verified: Overall {res_loaded['overall']*100:.1f}%")


if __name__ == "__main__":
    main()
