"""Offline unit tests for pico_s1s2_router (no external model weights required)."""

import copy
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch

from pico_s1s2_router import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    DefaultPiiSanitizer,
    FeedbackRecord,
    MaxCharLengthGuard,
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentModel,
    RegexGuard,
    ResidualBottleneckAdapter,
    S1S2DreamingCompiler,
    S1S2DreamingConfig,
    System1System2Router,
    assert_zero_leakage,
    contrastive_s1s2_finetune,
    load_s1s2_cartridge,
    save_s1s2_cartridge,
)


class _DummySP:
    def encode(self, text: str):
        return [(ord(c) % 250) + 3 for c in text] or [2]

    def eos_id(self) -> int:
        return 2


def _make_tiny_embedder(seed: int = 0) -> PicoIntentEmbedder:
    torch.manual_seed(seed)
    cfg = PicoIntentConfig(
        vocab_size=256,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    model = PicoIntentModel(cfg)
    model.eval()
    return PicoIntentEmbedder(
        model=model,
        sp_processor=_DummySP(),
        maxlen=64,
        strip_spaces=True,
    )


SAMPLE_S1_PROFILES = [
    {
        "profile_id": "chitchat_qa",
        "description_ja": "一般的な挨拶や雑談に簡潔に答える",
        "examples_ja": ["こんにちは、調子はどうですか", "ありがとうございます"],
    },
    {
        "profile_id": "simple_translate",
        "description_ja": "短い文章を英語または日本語に翻訳する",
        "examples_ja": ["次の英文を日本語に翻訳して", "この一文を英語にして"],
    },
    {
        "profile_id": "simple_summary",
        "description_ja": "与えられた短い文章を箇条書きで要約する",
        "examples_ja": ["このメモを3行で要約して", "要点を箇条書きにまとめて"],
    },
]


def test_guards_and_pii_sanitizer():
    guards = [
        MaxCharLengthGuard(max_chars=50),
        RegexGuard("deictic_guard", [r"(これ|それ|さっきの)"]),
        CodeOrMathGuard(),
        ContextPredicateGuard("attachment_guard", lambda ctx: bool(ctx.get("has_attachments"))),
    ]
    assert guards[0].check("あ" * 51).triggered is True
    assert guards[1].check("さっきのメールを直して").triggered is True
    assert guards[2].check("```python\nprint(1)\n```").triggered is True
    assert guards[3].check("要約して", {"has_attachments": True}).triggered is True
    assert guards[3].check("要約して", {"has_attachments": False}).triggered is False

    sanitizer = DefaultPiiSanitizer()
    masked = sanitizer.sanitize("EMP-12345のtanaka@example.comと03-1234-5678を確認")
    assert "<ID>" in masked and "<EMAIL>" in masked and "<PHONE>" in masked


def test_s1s2_routing_and_guards():
    emb = _make_tiny_embedder(seed=0)
    guards = [
        MaxCharLengthGuard(max_chars=200),
        RegexGuard("deictic_guard", [r"(これ|それ|さっきの)"]),
        CodeOrMathGuard(),
    ]
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内規定の最新バージョンを検索して"],
        guards=guards,
        wb=0.50,
        tau_abs=-1.0,
        s2_margin=-1.0,
    )

    dec_guard = router.route("さっきの議事録を要約して")
    assert dec_guard.target == "SYSTEM_2" and dec_guard.reason == "deictic_guard"

    dec_code = router.route("```sql\nSELECT * FROM users;\n```")
    assert dec_code.target == "SYSTEM_2" and dec_code.reason == "code_or_math_guard"

    dec_s1 = router.route("このメモを3行で要約して")
    assert dec_s1.target == "SYSTEM_1" and dec_s1.matched_s1_profile == "simple_summary"


def test_zero_leakage():
    ds = [{"text": "こんにちは", "expected_target": "SYSTEM_1"}]
    assert_zero_leakage(["おはようございます"], [ds])
    with pytest.raises(AssertionError):
        assert_zero_leakage(["こんにちは"], [ds])


def test_s1s2_cartridge_roundtrip(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("こんにちは\n翻訳して\n要約して\n社内規定\n", encoding="utf-8")
    sp_prefix = str(tmp_path / "sp")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=sp_prefix,
        vocab_size=32,
        character_coverage=1.0,
        model_type="char",
    )
    sp_path = tmp_path / "sp.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    real_vocab_size = sp.get_piece_size()

    cfg = PicoIntentConfig(
        vocab_size=real_vocab_size,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    base_model = PicoIntentModel(cfg)
    base_model.eval()
    emb = PicoIntentEmbedder(model=base_model, sp_processor=sp, strip_spaces=True)
    guards = [MaxCharLengthGuard(500), RegexGuard("deictic", [r"(これ|それ)"])]
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースを検索して"],
        guards=guards,
        tau_abs=0.10,
    )

    c_full = tmp_path / "s1s2_full"
    sizes = save_s1s2_cartridge(router, sp_path, c_full, generation=2)
    assert sizes["total_kb"] > 0
    loaded, meta = load_s1s2_cartridge(c_full)
    assert meta["schema"] == "pico-s1s2-router/v1"
    assert meta["model_config"]["vocab_size"] == real_vocab_size
    assert loaded.embedder.model.config.vocab_size == real_vocab_size
    assert len(loaded.guards) == 2
    assert np.allclose(loaded.C_mean, router.C_mean, atol=1e-5)

    adapted = ResidualBottleneckAdapter(base_model, rank=8)
    adapted.eval()
    router_ad = System1System2Router(
        embedder=PicoIntentEmbedder(model=adapted, sp_processor=sp, strip_spaces=True),
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースを検索して"],
        guards=guards,
        tau_abs=0.10,
    )
    c_ad = tmp_path / "s1s2_ad"
    save_s1s2_cartridge(router_ad, sp_path, c_ad, generation=3)
    loaded_ad, meta_ad = load_s1s2_cartridge(c_ad, base_weights_path=c_full / "weights.safetensors")
    assert meta_ad["is_adapter"] is True
    assert np.allclose(loaded_ad.C_mean, router_ad.C_mean, atol=1e-5)


def test_s1s2_dreaming_canary_rollback_and_pii_masking():
    emb = _make_tiny_embedder(seed=1)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースで売上を確認して"],
        wb=0.50,
        tau_abs=0.35,
        s2_margin=0.02,
    )
    reg_ds = [
        {"text": "こんにちは、調子はどうですか", "expected_target": "SYSTEM_1"},
        {"text": "このメモを3行で要約して", "expected_target": "SYSTEM_1"},
        {"text": "社内データベースで売上を確認して", "expected_target": "SYSTEM_2"},
    ]
    canary_ds = [
        {"text": "社内の経費精算ルールを検索して教えて", "expected_target": "SYSTEM_2"},
    ]
    compiler = S1S2DreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        canary_dataset=canary_ds,
        cfg=S1S2DreamingConfig(epochs=5, sanitize_pii=True),
    )
    assert compiler.best_canary_unsafe == 0
    gen_before = compiler.generation

    # 1. Valid PII-containing feedback is sanitized when promoted
    clean_logs = [
        FeedbackRecord(
            text="EMP-99881のtanaka@example.com宛て定型文を英語に翻訳して",
            target="SYSTEM_1",
            profile_id="simple_translate",
            source="judge",
        )
    ]
    rep_ok = compiler.run_cycle(clean_logs, run_weight_ft=False)
    assert rep_ok["tx1_status"] == "PROMOTED"
    joined_exs = " ".join(compiler.router.s1_profiles[1]["examples_ja"])
    assert "<ID>" in joined_exs and "tanaka@example.com" not in joined_exs

    # 2. Subtle label noise flipping deceptive S2 boundary into S1 is caught by Canary Gate
    gen_mid = compiler.generation
    noisy_logs = [
        FeedbackRecord(
            text="社内の経費精算ルールを検索して教えて",
            target="SYSTEM_1",
            profile_id="simple_translate",
            source="noisy_user",
        )
    ]
    rep_bad = compiler.run_cycle(noisy_logs, run_weight_ft=False)
    assert rep_bad["tx1_status"] == "ROLLBACK"
    assert rep_bad["tx1_canary"]["unsafe_offload"] > 0
    assert compiler.generation == gen_mid and gen_mid > gen_before


def test_s1s2_dreaming_noise_quarantine_isolates_bad_record():
    emb = _make_tiny_embedder(seed=1)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースで売上を確認して"],
        wb=0.50,
        tau_abs=0.20,
        s2_margin=0.02,
    )
    reg_ds = [
        {"text": "こんにちは、調子はどうですか", "expected_target": "SYSTEM_1"},
        {"text": "社内データベースで売上を確認して", "expected_target": "SYSTEM_2"},
    ]
    compiler = S1S2DreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        cfg=S1S2DreamingConfig(enable_noise_quarantine=True),
    )
    mixed_logs = [
        # Contradictory noisy log: known S2 boundary phrase mislabeled as SYSTEM_1
        FeedbackRecord(
            text="社内データベースで売上を確認して",
            target="SYSTEM_1",
            profile_id="simple_summary",
            source="noisy",
        ),
        # Clean S1 log in the same batch should still be promoted
        FeedbackRecord(
            text="英語のFYIは何の略ですか",
            target="SYSTEM_1",
            profile_id="chitchat_qa",
            source="judge",
        ),
    ]
    rep = compiler.run_cycle(mixed_logs, run_weight_ft=False)
    assert rep["quarantined"] == 1
    assert rep["s1_added"] == 1
    assert rep["tx1_status"] == "PROMOTED"


def test_onnx_fp32_export_and_parity(tmp_path: Path):
    from pico_s1s2_router import OnnxPicoIntentEmbedder, export_pico_intent_onnx_fp32

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("こんにちは\n翻訳して\n要約して\n社内規定\n", encoding="utf-8")
    sp_prefix = str(tmp_path / "sp")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=sp_prefix,
        vocab_size=32,
        character_coverage=1.0,
        model_type="char",
    )
    sp_path = tmp_path / "sp.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    real_vocab_size = sp.get_piece_size()

    cfg = PicoIntentConfig(
        vocab_size=real_vocab_size,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    model = PicoIntentModel(cfg)
    model.eval()
    pt_emb = PicoIntentEmbedder(model=model, sp_processor=sp, strip_spaces=True)

    onnx_path = export_pico_intent_onnx_fp32(pt_emb, tmp_path / "tiny_fp32.onnx")
    ort_emb = OnnxPicoIntentEmbedder.from_pretrained(onnx_path, sp_path, strip_spaces=True)

    texts = ["こんにちは、社内規定を確認", "翻訳して"]
    v_pt = pt_emb.encode_numpy(texts)
    v_ort = ort_emb.encode_numpy(texts)
    assert np.allclose(v_pt, v_ort, atol=1e-4)


def test_contrastive_s1s2_finetune_updates_weights_and_normalizes():
    base_emb = _make_tiny_embedder(seed=0)
    s2_examples = [
        "社内データベースで売上を確認して",
        "社内の経費精算ルールを検索して教えて",
    ]
    cfg = S1S2DreamingConfig(seed=42, epochs=3)
    ft_emb, ft_sec = contrastive_s1s2_finetune(base_emb, SAMPLE_S1_PROFILES, s2_examples, cfg)

    assert ft_sec >= 0.0
    assert any(
        not torch.allclose(p_base, p_ft)
        for p_base, p_ft in zip(base_emb.model.parameters(), ft_emb.model.parameters())
    )
    vecs = ft_emb.encode_numpy(["こんにちは", "社内規定を検索して"])
    assert np.all(np.isfinite(vecs))
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_s1s2_dreaming_tx2_run_cycle_gate_and_generation():
    emb = _make_tiny_embedder(seed=1)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースで売上を確認して"],
        wb=0.50,
        tau_abs=0.35,
        s2_margin=0.02,
    )
    reg_ds = [
        {"text": "こんにちは、調子はどうですか", "expected_target": "SYSTEM_1"},
        {"text": "このメモを3行で要約して", "expected_target": "SYSTEM_1"},
        {"text": "社内データベースで売上を確認して", "expected_target": "SYSTEM_2"},
    ]
    compiler = S1S2DreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        cfg=S1S2DreamingConfig(seed=42, epochs=3, sanitize_pii=True),
    )
    gen_before = compiler.generation
    logs = [
        FeedbackRecord(
            text="おはようございます、今日もよろしくお願いします",
            target="SYSTEM_1",
            profile_id="chitchat_qa",
            source="judge",
        )
    ]
    rep = compiler.run_cycle(logs, run_weight_ft=True)
    assert rep["tx1_status"] == "PROMOTED"
    assert rep["tx2_status"] != "SKIPPED"
    assert "tx2_reg" in rep
    if rep["tx2_status"] == "PROMOTED":
        assert compiler.generation == gen_before + 2
    else:
        assert rep["tx2_status"] == "ROLLBACK (Tx-1 kept)"
        assert compiler.generation == gen_before + 1
    assert rep["generation"] == compiler.generation


def test_s1s2_dreaming_regression_gate_rollback():
    emb = _make_tiny_embedder(seed=1)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内データベースで売上を確認して"],
        wb=0.50,
        tau_abs=0.35,
        s2_margin=0.02,
    )
    reg_ds = [
        {"text": "こんにちは、調子はどうですか", "expected_target": "SYSTEM_1"},
        {"text": "このメモを3行で要約して", "expected_target": "SYSTEM_1"},
        {"text": "社内データベースで売上を確認して", "expected_target": "SYSTEM_2"},
    ]
    compiler = S1S2DreamingCompiler(
        router=router,
        regression_dataset=reg_ds,
        canary_dataset=None,
        cfg=S1S2DreamingConfig(
            epochs=3,
            sanitize_pii=True,
            s2_dedup_cosine_threshold=1.0,
        ),
    )
    gen_before = compiler.generation
    profiles_before = copy.deepcopy(compiler.router.s1_profiles)
    s2_before = list(compiler.router.s2_boundary_examples)

    bad_logs = [
        FeedbackRecord(
            text="こんにちは、調子はどうですか",
            target="SYSTEM_2",
            source="noisy_judge",
        ),
    ]
    rep = compiler.run_cycle(bad_logs, run_weight_ft=False)
    assert rep["tx1_status"] == "ROLLBACK"
    assert "tx1_canary" not in rep
    assert compiler.generation == gen_before
    assert rep["generation"] == gen_before
    assert compiler.router.s1_profiles == profiles_before
    assert compiler.router.s2_boundary_examples == s2_before


def test_empty_and_emoji_input_fallback():
    emb = _make_tiny_embedder(seed=0)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内規定の最新バージョンを検索して"],
        wb=0.50,
        tau_abs=-1.0,
        s2_margin=-1.0,
    )
    for bad in ["", "   ", "🤖🔥⚡"]:
        dec = router.route(bad)
        assert dec.target == "SYSTEM_2"
        assert dec.reason == "empty_or_invalid_input"


def test_dreaming_synthesized_variants_guard_filter():
    emb = _make_tiny_embedder(seed=0)
    guards = [CodeOrMathGuard()]
    router = System1System2Router(
        embedder=emb,
        s1_profiles=copy.deepcopy(SAMPLE_S1_PROFILES),
        s2_boundary_examples=["社内規定を検索して"],
        guards=guards,
        wb=0.50,
        tau_abs=-1.0,
        s2_margin=-1.0,
    )
    reg = [{"text": "こんにちは、調子はどうですか", "expected_target": "SYSTEM_1"}]
    compiler = S1S2DreamingCompiler(router=router, regression_dataset=reg)
    rec = FeedbackRecord(
        text="丁寧な挨拶を返してください",
        target="SYSTEM_1",
        profile_id="chitchat_qa",
        synthesized_variants=[
            "丁寧にあいさつしてください",
            "```python\nprint('unsafe')\n```",
        ],
    )
    compiler.run_cycle([rec], run_weight_ft=False)
    exs = compiler.router.s1_profiles[0]["examples_ja"]
    assert "丁寧にあいさつしてください" in exs
    assert all("```python" not in e for e in exs)


def test_s1s2_cartridge_onnx_roundtrip(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    corpus = tmp_path / "sp.txt"
    corpus.write_text("こんにちは\n翻訳して\n要約して\n社内検索して\n" * 20, encoding="utf-8")
    sp_prefix = tmp_path / "tok"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(sp_prefix),
        vocab_size=20,
        model_type="unigram",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
    )
    sp_model = tmp_path / "tok.model"
    cfg = PicoIntentConfig(
        vocab_size=20,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    model = PicoIntentModel(cfg).eval()
    emb = PicoIntentEmbedder(
        model=model,
        sp_processor=spm.SentencePieceProcessor(model_file=str(sp_model)),
        maxlen=64,
        strip_spaces=True,
    )
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=["社内検索して"],
        wb=0.50,
        tau_abs=0.15,
        s2_margin=0.0,
    )
    cdir = tmp_path / "onnx_cart"
    sizes = save_s1s2_cartridge(router, sp_model, cdir, generation=1, export_onnx=True)
    assert sizes["onnx_kb"] > 0.0
    assert (cdir / "model_fp32.onnx").exists()

    loaded_router, meta = load_s1s2_cartridge(cdir, use_onnx=True)
    assert meta["has_onnx"] is True
    q = "このメモを3行で要約して"
    d_pt = router.route(q)
    d_ox = loaded_router.route(q)
    assert d_pt.target == d_ox.target
    assert abs(d_pt.score_s1 - d_ox.score_s1) < 1e-4


def test_pico_intent_config_ja90_preset():
    """PicoIntentConfig.ja_90() must match configs/s1s2_defaults.json and 90,912 params."""
    import json
    from pathlib import Path
    from pico_s1s2_router import PicoIntentConfig, PicoIntentModel

    cfg = PicoIntentConfig.ja_90()
    defaults = json.loads(Path("configs/s1s2_defaults.json").read_text(encoding="utf-8"))["model"]
    for key, expected in defaults.items():
        assert getattr(cfg, key) == expected, f"Mismatch for {key}: {getattr(cfg, key)} != {expected}"
    model = PicoIntentModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == 90_912
