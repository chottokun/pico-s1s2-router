"""Offline unit tests for Stage 1-3 pretraining pipeline and CLI demo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from pico_s1s2_router import (
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentForMaskedLM,
    PicoIntentModel,
)


def test_default_parameter_counts():
    cfg = PicoIntentConfig(
        vocab_size=3072,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    base = PicoIntentModel(cfg)
    mlm = PicoIntentForMaskedLM(cfg)
    assert sum(p.numel() for p in base.parameters()) == 90_912
    assert sum(p.numel() for p in mlm.parameters()) == 127_146


def test_offline_three_stage_pretraining_smoke(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}

    corpus_path = tmp_path / "mini_corpus.txt"
    lines = [
        "日本語の自然言語処理システムは軽量な埋め込みモデルで高速に動作します。",
        "ルーターは定型的な質問を軽量モデルへ振り分け複雑な推論を上位モデルへ送ります。",
        "翻訳や要約や挨拶などの単純なタスクはローカル環境で数ミリ秒で処理できます。",
        "社内データベース検索やコード生成や契約レビューは慎重な検証が必要です。",
        "毎日の運用ログから安全に境界表現を更新し誤ルーティングを減らします。",
    ] * 16
    corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Stage 1: Train tiny SentencePiece tokenizer
    tok_dir = tmp_path / "stage1_tok"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "training" / "train_tokenizer.py"),
            "--input-text",
            str(corpus_path),
            "--output-dir",
            str(tok_dir),
            "--vocab-size",
            "372",
            "--character-coverage",
            "1.0",
        ],
        check=True,
        env=env,
    )
    sp_model = tok_dir / "pico_intent_ja_sp.model"
    assert sp_model.exists()

    # Stage 2: Tiny MLM pretraining
    mlm_dir = tmp_path / "stage2_mlm"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "training" / "pretrain_mlm.py"),
            "--tokenizer",
            str(sp_model),
            "--input-text",
            str(corpus_path),
            "--output-dir",
            str(mlm_dir),
            "--steps",
            "2",
            "--batch-size",
            "8",
            "--device",
            "cpu",
        ],
        check=True,
        env=env,
    )
    mlm_weights = mlm_dir / "pico_intent_ja_90_mlm_base.safetensors"
    assert mlm_weights.exists()

    # Stage 3: Tiny offline distillation (teacher=none MNRL-only smoke mode)
    triplets_path = tmp_path / "triplets.jsonl"
    triplets = [
        {
            "premise": "このメモを3行で要約してください",
            "positive": "与えられた文章を短く要約する",
            "negative": "社内データベースの障害原因を調査する",
        },
        {
            "premise": "英語に翻訳してください",
            "positive": "日本語を英語へ訳す",
            "negative": "契約書の法務リスクを精査する",
        },
    ] * 8
    triplets_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in triplets) + "\n",
        encoding="utf-8",
    )

    distill_dir = tmp_path / "stage3_distill"
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "training" / "distill_general.py"),
            "--tokenizer",
            str(sp_model),
            "--base-weights",
            str(mlm_weights),
            "--triplets-jsonl",
            str(triplets_path),
            "--output-dir",
            str(distill_dir),
            "--teacher",
            "none",
            "--batch-size",
            "4",
            "--n-train",
            "12",
            "--n-eval",
            "4",
            "--device",
            "cpu",
        ],
        check=True,
        env=env,
    )
    out_weights = distill_dir / "pico_intent_ja_90.safetensors"
    assert out_weights.exists()

    # Verify loading into PicoIntentEmbedder
    emb = PicoIntentEmbedder.from_pretrained(
        sp_model_path=sp_model,
        weights_path=out_weights,
        config_dict={
            "vocab_size": 372,
            "projections": 10,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 1,
            "num_hidden_layers": 2,
            "embedding_size": 1024,
        },
        strip_spaces=True,
    )
    vecs = emb.encode_numpy(["短い文章を要約して"])
    assert vecs.shape == (1, 1024)
    assert abs(float((vecs[0] ** 2).sum()) - 1.0) < 1e-4


def test_demo_cli_one_shot():
    repo_root = Path(__file__).resolve().parents[1]
    model_dir = repo_root / "models"
    if not (model_dir / "pico_intent_ja_90_fp32.onnx").exists():
        return
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    res_s1 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "examples" / "demo_cli.py"),
            "--model-dir",
            str(model_dir),
            "--backend",
            "onnx",
            "--query",
            "このメモを3行で要約してください",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "[SYSTEM_1]" in res_s1.stdout

    res_emoji = subprocess.run(
        [
            sys.executable,
            str(repo_root / "examples" / "demo_cli.py"),
            "--model-dir",
            str(model_dir),
            "--backend",
            "onnx",
            "--query",
            "🤖🔥⚡",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "[SYSTEM_2]" in res_emoji.stdout
    assert "empty_or_invalid_input" in res_emoji.stdout
