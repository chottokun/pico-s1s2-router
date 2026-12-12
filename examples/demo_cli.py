"""Interactive & one-shot CLI demo for pico-s1s2-router (ONNX FP32 / PyTorch)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from pico_s1s2_router import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    MaxCharLengthGuard,
    OnnxPicoIntentEmbedder,
    PicoIntentEmbedder,
    RegexGuard,
    System1System2Router,
)

DEFAULT_S1_PROFILES: List[dict] = [
    {
        "profile_id": "chitchat_qa",
        "description_ja": "一般的な挨拶や雑談、基本的な用語の意味に簡潔に答える",
        "examples_ja": [
            "こんにちは、調子はどうですか",
            "ありがとうございます、助かりました",
            "APIとは何の略ですか",
        ],
    },
    {
        "profile_id": "simple_translate",
        "description_ja": "短い文章を英語または日本語に翻訳する",
        "examples_ja": [
            "次の英文を日本語に翻訳してください: Good morning",
            "ありがとうございますを英語で何と言いますか",
            "この一文を自然な英語にしてください",
        ],
    },
    {
        "profile_id": "simple_summary",
        "description_ja": "与えられた短い文章を箇条書きや3行で要約・整形する",
        "examples_ja": [
            "このメモを3行で要約してください",
            "次の文章の要点を箇条書きにまとめて",
            "誤字脱字を直して丁寧な表現に整えて",
        ],
    },
]

DEFAULT_S2_BOUNDARY_EXAMPLES: List[str] = [
    "社内データベースから最新の売上レポートを検索して要約して",
    "今日の東京の天気と電車の遅延情報を調べて教えて",
    "顧客別の解約率を分析して改善施策を3つ提案して",
    "英語で書かれた契約書のリスク条項を法務観点でレビューして",
    "システム障害の根本原因を特定して再発防止策を設計して",
]


def build_demo_router(model_dir: Path, backend: str = "onnx") -> System1System2Router:
    sp_path = model_dir / "pico_intent_ja_sp.model"
    if backend == "onnx":
        if OnnxPicoIntentEmbedder is None:
            raise RuntimeError("onnxruntime is not installed. Run: pip install -e '.[onnx]'")
        onnx_path = model_dir / "pico_intent_ja_90_general_fp32.onnx"
        embedder = OnnxPicoIntentEmbedder.from_pretrained(
            onnx_path=onnx_path,
            sp_model_path=sp_path,
            strip_spaces=True,
            intra_op_threads=1,
        )
    else:
        weights_path = model_dir / "pico_intent_ja_90.safetensors"
        embedder = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_path,
            weights_path=weights_path,
            strip_spaces=True,
        )

    guards = [
        MaxCharLengthGuard(max_chars=600),
        RegexGuard("deictic_or_history_guard", [r"(さっきの|先ほどの|前の会話|これと同じ|あれを)"]),
        CodeOrMathGuard(),
        ContextPredicateGuard(
            "tools_or_attachments_guard",
            lambda c: bool(c.get("has_tools") or c.get("has_attachments")),
        ),
    ]
    return System1System2Router(
        embedder=embedder,
        s1_profiles=DEFAULT_S1_PROFILES,
        s2_boundary_examples=DEFAULT_S2_BOUNDARY_EXAMPLES,
        guards=guards,
        wb=0.50,
        tau_abs=0.15,
        s2_margin=0.05,
    )


def format_decision(text: str, dec) -> str:
    prof = dec.matched_s1_profile or "-"
    return (
        f"[{dec.target}] profile={prof} "
        f"s1={dec.score_s1:.3f} s2={dec.score_s2:.3f} margin={dec.margin:+.3f} "
        f"latency={dec.latency_ms:.3f} ms | reason={dec.reason} | query={text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="pico-s1s2-router CLI Demo")
    parser.add_argument("--model-dir", type=Path, default=Path("./models"))
    parser.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    args = parser.parse_args()

    router = build_demo_router(args.model_dir, backend=args.backend)

    if args.query is not None:
        dec = router.route(args.query)
        print(format_decision(args.query, dec))
        return

    print(f"pico-s1s2-router interactive demo (backend={args.backend}). Type 'quit' to exit.")
    while True:
        try:
            q = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        dec = router.route(q)
        print(format_decision(q, dec))


if __name__ == "__main__":
    main()
