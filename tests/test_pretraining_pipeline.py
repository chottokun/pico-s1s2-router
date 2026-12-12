"""Offline unit tests for Stage 1-3 pretraining pipeline and CLI demo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch
from safetensors.torch import save_file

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
    onnx_path = model_dir / "pico_intent_ja_90_general_fp32.onnx"
    if not onnx_path.exists():
        pytest.skip(f"ONNX model not found at {onnx_path}")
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


def test_distill_general_with_mock_teacher(tmp_path: Path, monkeypatch, capsys):
    repo_root = Path(__file__).resolve().parents[1]
    training_dir = str(repo_root / "training")
    monkeypatch.syspath_prepend(training_dir)

    # Tiny SentencePiece tokenizer + matching base weights
    corpus_path = tmp_path / "mini.txt"
    corpus_path.write_text("このメモを要約して\n英語に翻訳して\n社内規定を検索して\n" * 10, encoding="utf-8")
    sp_prefix = tmp_path / "sp"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(sp_prefix),
        vocab_size=64,
        character_coverage=1.0,
        model_type="char",
        hard_vocab_limit=False,
    )
    sp_model = tmp_path / "sp.model"
    vocab_size = spm.SentencePieceProcessor(model_file=str(sp_model)).get_piece_size()

    cfg = PicoIntentConfig(
        vocab_size=vocab_size,
        projections=10,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_hidden_layers=2,
        embedding_size=1024,
    )
    base_weights = tmp_path / "base.safetensors"
    save_file(PicoIntentModel(cfg).state_dict(), str(base_weights))

    triplets_path = tmp_path / "triplets.jsonl"
    triplets = [
        {"premise": "このメモを要約して", "positive": "短く要約する", "negative": "社内規定を検索して"},
        {"premise": "英語に翻訳して", "positive": "英語へ訳す", "negative": "障害原因を調査して"},
    ] * 4
    triplets_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in triplets) + "\n", encoding="utf-8")

    # Mock sentence_transformers.SentenceTransformer
    encode_calls: list[list[str]] = []

    class _MockSentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu"):
            self.model_name = model_name
            self.device = device

        def encode(self, texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
            encode_calls.append(list(texts))
            rng = np.random.default_rng(123)
            vecs = rng.standard_normal((len(texts), 1024)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / np.maximum(norms, 1e-12)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = _MockSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    out_dir = tmp_path / "distill_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distill_general.py",
            "--tokenizer",
            str(sp_model),
            "--base-weights",
            str(base_weights),
            "--triplets-jsonl",
            str(triplets_path),
            "--output-dir",
            str(out_dir),
            "--teacher",
            "mock-teacher/ruri-stub",
            "--batch-size",
            "4",
            "--distill-weight",
            "1.0",
            "--device",
            "cpu",
        ],
    )

    import distill_general

    distill_general.main()

    import re

    captured = capsys.readouterr().out
    assert "teacher eval triplet acc:" in captured
    distill_matches = re.findall(r"distill=([0-9]+(?:\.[0-9]+)?)", captured)
    assert distill_matches and any(float(val) > 0.0 for val in distill_matches)
    assert len(encode_calls) == 1 and len(encode_calls[0]) > 0
    assert (out_dir / "pico_intent_ja_90.safetensors").exists()
    assert (out_dir / "config.json").exists()
