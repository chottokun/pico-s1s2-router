"""Unit tests for common core boundaries (TextEmbedder, route_with_features, model_fingerprint, GuardContext)."""

from __future__ import annotations

import copy
import re
import typing
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pytest
import sentencepiece as spm
import torch
from safetensors.torch import save_file

import pico_s1s2_router.embedder as embedder_mod
import pico_s1s2_router.fingerprint as fingerprint_mod
import pico_s1s2_router.onnx_embedder as onnx_embedder_mod
from pico_s1s2_router import (
    FINGERPRINT_VERSION,
    CodeOrMathGuard,
    ContextPredicateGuard,
    GuardContext,
    GuardResult,
    GuardRule,
    MaxCharLengthGuard,
    OnnxPicoIntentEmbedder,
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentModel,
    RegexGuard,
    ResidualBottleneckAdapter,
    S1S2DreamingConfig,
    System1System2Router,
    TextEmbedder,
    char_ngrams,
    compute_model_fingerprint,
    compute_model_fingerprint_from_files,
    contrastive_s1s2_finetune,
    export_pico_intent_onnx_fp32,
)


class _DummySP:
    def encode(self, text: str):
        return [(ord(c) % 250) + 3 for c in text] or [2]

    def eos_id(self) -> int:
        return 2


def _make_tiny_config(embedding_size: int = 64) -> PicoIntentConfig:
    return PicoIntentConfig(
        vocab_size=256,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=embedding_size,
    )


def _make_tiny_embedder(seed: int = 0, embedding_size: int = 64) -> PicoIntentEmbedder:
    torch.manual_seed(seed)
    cfg = _make_tiny_config(embedding_size=embedding_size)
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
]

SAMPLE_S2_BOUNDARY = [
    "最新ニュースをWeb検索して根拠付きで比較して",
    "契約書の法的リスクを条文ごとに精査して",
]


def test_pytorch_embedder_satisfies_text_embedder_protocol():
    base_emb = _make_tiny_embedder(seed=1, embedding_size=64)
    adapter_model = ResidualBottleneckAdapter(base_emb.model, rank=8, dropout=0.0)
    adapter_emb = PicoIntentEmbedder(adapter_model, _DummySP(), maxlen=64, strip_spaces=True)

    for emb in (base_emb, adapter_emb):
        assert isinstance(emb, TextEmbedder)
        assert emb.embedding_size == 64
        assert emb.maxlen == 64
        assert emb.strip_spaces is True
        assert re.match(r"^fp1:[0-9a-f]{64}$", emb.model_fingerprint)

        v1 = emb.encode_one("こんにちは")
        v2 = emb.encode_numpy(["こんにちは"])[0]
        assert v1.shape == (64,)
        assert v1.dtype == np.float32
        assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5
        np.testing.assert_array_equal(v1, v2)
        assert emb.encode_numpy([]).shape == (0, 64)


def test_onnx_embedder_satisfies_text_embedder_protocol(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    pt_emb = _make_tiny_embedder(seed=2, embedding_size=64)
    onnx_path = tmp_path / "tiny.onnx"
    export_pico_intent_onnx_fp32(pt_emb, onnx_path)

    ort_emb = OnnxPicoIntentEmbedder(
        onnx_path=onnx_path,
        sp_processor=_DummySP(),
        maxlen=64,
        strip_spaces=True,
    )
    assert isinstance(ort_emb, TextEmbedder)
    assert ort_emb.embedding_size == 64
    assert ort_emb.maxlen == 64
    assert ort_emb.strip_spaces is True
    assert re.match(r"^fp1:[0-9a-f]{64}$", ort_emb.model_fingerprint)

    v1 = ort_emb.encode_one("こんにちは")
    v2 = ort_emb.encode_numpy(["こんにちは"])[0]
    assert v1.shape == (64,)
    assert v1.dtype == np.float32
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5
    np.testing.assert_array_equal(v1, v2)
    assert ort_emb.encode_numpy([]).shape == (0, 64)


def test_custom_numpy_embedder_satisfies_protocol_and_routes():
    class PureNumpyEmbedder:
        embedding_size = 16
        strip_spaces = True
        maxlen = 64
        model_fingerprint = f"{FINGERPRINT_VERSION}:{'a' * 64}"

        def encode_one(self, text: str) -> np.ndarray:
            vec = np.zeros(self.embedding_size, dtype=np.float32)
            for ch in text:
                vec[ord(ch) % self.embedding_size] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            else:
                vec[0] = 1.0
            return vec

        def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
            items = list(texts)
            if not items:
                return np.zeros((0, self.embedding_size), dtype=np.float32)
            return np.vstack([self.encode_one(t) for t in items])

    emb = PureNumpyEmbedder()
    assert isinstance(emb, TextEmbedder)
    router = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=SAMPLE_S2_BOUNDARY,
        tau_abs=0.10,
    )
    dec = router.route("こんにちは、調子はどうですか")
    assert dec.target in ("SYSTEM_1", "SYSTEM_2")


def test_route_with_features_matches_route_across_all_branches():
    emb = _make_tiny_embedder(seed=3, embedding_size=64)
    guards = [
        RegexGuard("deictic_guard", [r"^(これ|それ|あれ)"]),
        CodeOrMathGuard(),
        ContextPredicateGuard("attachment_guard", lambda ctx: bool(ctx.get("has_attachments"))),
    ]

    def _assert_equivalent(rtr: System1System2Router, text: str, ctx: Optional[dict] = None) -> None:
        q_vec = emb.encode_one(text)
        ng = char_ngrams(text)
        d_route = rtr.route(text, context=ctx)
        d_feat_full = rtr.route_with_features(text, q_vec=q_vec, ngrams=ng, context=ctx)
        d_feat_auto_ng = rtr.route_with_features(text, q_vec=q_vec, context=ctx)
        for d in (d_feat_full, d_feat_auto_ng):
            assert d.target == d_route.target
            assert d.reason == d_route.reason
            assert d.matched_s1_profile == d_route.matched_s1_profile
            assert d.score_s1 == pytest.approx(d_route.score_s1, abs=1e-7)
            assert d.score_s2 == pytest.approx(d_route.score_s2, abs=1e-7)
            assert d.margin == pytest.approx(d_route.margin, abs=1e-7)

    # S1 accepted branch
    r_accept = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=SAMPLE_S2_BOUNDARY,
        guards=guards,
        tau_abs=0.0,
        s2_margin=-1.0,
    )
    assert r_accept.route("こんにちは、調子はどうですか").reason == "accepted_s1"
    _assert_equivalent(r_accept, "こんにちは、調子はどうですか")

    # S2 boundary suppression branch
    r_suppress = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=SAMPLE_S2_BOUNDARY,
        guards=guards,
        tau_abs=0.0,
        s2_margin=10.0,
    )
    assert r_suppress.route("最新ニュースをWeb検索して根拠付きで比較して").reason == "s2_boundary_suppression"
    _assert_equivalent(r_suppress, "最新ニュースをWeb検索して根拠付きで比較して")

    # Low S1 confidence branch
    r_low = System1System2Router(
        embedder=emb,
        s1_profiles=SAMPLE_S1_PROFILES,
        s2_boundary_examples=SAMPLE_S2_BOUNDARY,
        guards=guards,
        tau_abs=10.0,
        s2_margin=0.0,
    )
    assert r_low.route("こんにちは").reason == "low_s1_confidence"
    _assert_equivalent(r_low, "こんにちは")

    # Pre-routing guards & empty/emoji
    assert r_accept.route("これを要約して").reason == "deictic_guard"
    _assert_equivalent(r_accept, "これを要約して")
    assert r_accept.route("```python\nprint(1)\n```").reason == "code_or_math_guard"
    _assert_equivalent(r_accept, "```python\nprint(1)\n```")
    assert r_accept.route("こんにちは", context={"has_attachments": True}).reason == "attachment_guard"
    _assert_equivalent(r_accept, "こんにちは", {"has_attachments": True})
    assert r_accept.route("").reason == "empty_or_invalid_input"
    _assert_equivalent(r_accept, "")
    assert r_accept.route("😀✨").reason == "empty_or_invalid_input"
    _assert_equivalent(r_accept, "😀✨")

    # Empty s1_profiles branch
    r_empty = System1System2Router(
        embedder=emb,
        s1_profiles=[],
        s2_boundary_examples=SAMPLE_S2_BOUNDARY,
        guards=guards,
    )
    assert r_empty.route("こんにちは").reason == "no_s1_profiles"
    _assert_equivalent(r_empty, "こんにちは")


def test_single_encode_reused_across_two_routers():
    class CountingWrapper:
        def __init__(self, inner: TextEmbedder):
            self._inner = inner
            self.encode_one_calls = 0
            self.encode_numpy_calls = 0

        @property
        def embedding_size(self) -> int:
            return self._inner.embedding_size

        @property
        def strip_spaces(self) -> bool:
            return self._inner.strip_spaces

        @property
        def maxlen(self) -> int:
            return self._inner.maxlen

        @property
        def model_fingerprint(self) -> str:
            return self._inner.model_fingerprint

        def encode_one(self, text: str) -> np.ndarray:
            self.encode_one_calls += 1
            return self._inner.encode_one(text)

        def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
            self.encode_numpy_calls += 1
            return self._inner.encode_numpy(texts)

    wrapper = CountingWrapper(_make_tiny_embedder(seed=4, embedding_size=64))
    r1 = System1System2Router(wrapper, SAMPLE_S1_PROFILES, SAMPLE_S2_BOUNDARY, tau_abs=0.10)
    r2 = System1System2Router(wrapper, [SAMPLE_S1_PROFILES[1]], SAMPLE_S2_BOUNDARY, tau_abs=0.25, wb=0.4)

    wrapper.encode_one_calls = 0
    wrapper.encode_numpy_calls = 0

    query = "次の英文を日本語に翻訳して"
    q_vec = wrapper.encode_one(query)
    ng = char_ngrams(query)
    d1 = r1.route_with_features(query, q_vec=q_vec, ngrams=ng)
    d2 = r2.route_with_features(query, q_vec=q_vec, ngrams=ng)

    assert wrapper.encode_one_calls == 1
    assert wrapper.encode_numpy_calls == 0

    ref1 = r1.route(query)
    ref2 = r2.route(query)
    assert (d1.target, d1.reason, d1.matched_s1_profile) == (ref1.target, ref1.reason, ref1.matched_s1_profile)
    assert (d2.target, d2.reason, d2.matched_s1_profile) == (ref2.target, ref2.reason, ref2.matched_s1_profile)
    assert d1.score_s1 == pytest.approx(ref1.score_s1, abs=1e-7)
    assert d2.score_s1 == pytest.approx(ref2.score_s1, abs=1e-7)


def test_route_with_features_rejects_invalid_inputs():
    emb = _make_tiny_embedder(seed=5, embedding_size=64)
    router = System1System2Router(emb, SAMPLE_S1_PROFILES, SAMPLE_S2_BOUNDARY)
    valid_q = emb.encode_one("こんにちは")

    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=valid_q[None, :])
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=valid_q[:-1])

    nan_q = valid_q.copy()
    nan_q[0] = np.nan
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=nan_q)

    inf_q = valid_q.copy()
    inf_q[0] = np.inf
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=inf_q)

    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=np.zeros(64, dtype=np.float32))
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=valid_q * 2.0)
    with pytest.raises(ValueError):
        router.route_with_features("こんにちは", q_vec=valid_q * 0.5)

    with pytest.raises(TypeError):
        router.route_with_features("こんにちは", q_vec=valid_q, ngrams="abc")
    with pytest.raises(TypeError):
        router.route_with_features("こんにちは", q_vec=valid_q, ngrams=b"abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        router.route_with_features("こんにちは", q_vec=valid_q, ngrams=[1, 2])  # type: ignore[list-item]

    fallback = router.route_with_features("こんにちは", q_vec=valid_q, ngrams=[])
    assert fallback.target == "SYSTEM_2"
    assert fallback.reason == "empty_or_invalid_input"


def test_legacy_embedder_without_encode_one_still_routes():
    inner = _make_tiny_embedder(seed=6, embedding_size=64)

    class LegacyEmbedder:
        embedding_size = inner.embedding_size

        def encode_numpy(self, texts: Iterable[str]) -> np.ndarray:
            return inner.encode_numpy(texts)

    legacy = LegacyEmbedder()
    assert not hasattr(legacy, "encode_one")
    router = System1System2Router(legacy, SAMPLE_S1_PROFILES, SAMPLE_S2_BOUNDARY, tau_abs=0.10)  # type: ignore[arg-type]
    dec = router.route("こんにちは、調子はどうですか")
    assert dec.target in ("SYSTEM_1", "SYSTEM_2")


def test_compute_model_fingerprint_determinism_and_sensitivity():
    base_kwargs = dict(
        weights_digest="A" * 64,
        tokenizer_digest="B" * 64,
        variant="General_Distilled_PyTorch",
        embedding_size=1024,
        strip_spaces=False,
        maxlen=128,
        weights_source="file_sha256",
        tokenizer_source="file_sha256",
    )
    fp_base = compute_model_fingerprint(**base_kwargs)
    assert re.match(r"^fp1:[0-9a-f]{64}$", fp_base)
    assert len(fp_base) == 68

    # Lowercase normalization produces identical fingerprint
    lower_kwargs = dict(base_kwargs, weights_digest="a" * 64, tokenizer_digest="b" * 64, variant="general_distilled_pytorch")
    assert compute_model_fingerprint(**lower_kwargs) == fp_base

    # Changing any single field produces a different fingerprint
    mutations = [
        {"weights_digest": "c" * 64},
        {"tokenizer_digest": "d" * 64},
        {"variant": "sts_specialized_pytorch"},
        {"embedding_size": 512},
        {"strip_spaces": True},
        {"maxlen": 64},
        {"weights_source": "in_memory_state_dict"},
        {"tokenizer_source": "in_memory_custom"},
    ]
    for mut in mutations:
        kw = dict(base_kwargs, **mut)
        assert compute_model_fingerprint(**kw) != fp_base


def test_model_fingerprint_no_disk_io_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def _fail_sha256_file(*args, **kwargs):
        raise AssertionError("sha256_file must not be called in no-disk-I/O path")

    monkeypatch.setattr(fingerprint_mod, "sha256_file", _fail_sha256_file)
    monkeypatch.setattr(embedder_mod, "sha256_file", _fail_sha256_file)
    monkeypatch.setattr(onnx_embedder_mod, "sha256_file", _fail_sha256_file)

    w_hex = "1" * 64
    t_hex = "2" * 64
    fp = compute_model_fingerprint(
        weights_digest=w_hex,
        tokenizer_digest=t_hex,
        variant="pytorch_fp32",
        embedding_size=64,
        strip_spaces=True,
        maxlen=64,
    )
    assert fp.startswith("fp1:")

    pt_emb = PicoIntentEmbedder(
        model=PicoIntentModel(_make_tiny_config(64)),
        sp_processor=_DummySP(),
        maxlen=64,
        strip_spaces=True,
        weights_sha256=w_hex,
        tokenizer_sha256=t_hex,
    )
    assert pt_emb.model_fingerprint == fp

    # Lazy evaluation check: from_pretrained without weights_sha256 does NOT call sha256_file during construction
    sp_file = Path("models/pico_intent_ja_sp.model")
    if sp_file.exists():
        cfg = _make_tiny_config(64)
        weights_file = tmp_path / "tiny.safetensors"
        save_file(PicoIntentModel(cfg).state_dict(), str(weights_file))
        lazy_emb = PicoIntentEmbedder.from_pretrained(
            sp_model_path=sp_file,
            weights_path=weights_file,
            config_dict=cfg.to_dict(),
            maxlen=64,
            strip_spaces=True,
        )
        assert isinstance(lazy_emb, TextEmbedder)

    # ONNX no-disk-I/O path when weights_sha256 & tokenizer_sha256 are supplied
    if pytest.importorskip("onnxruntime", reason="onnxruntime required") and pytest.importorskip("onnx", reason="onnx required"):
        onnx_path = tmp_path / "no_io.onnx"
        export_pico_intent_onnx_fp32(pt_emb, onnx_path)
        ort_emb = OnnxPicoIntentEmbedder(
            onnx_path=onnx_path,
            sp_processor=_DummySP(),
            maxlen=64,
            strip_spaces=True,
            weights_sha256=w_hex,
            tokenizer_sha256=t_hex,
        )
        assert ort_emb.model_fingerprint.startswith("fp1:")


def test_text_embedder_isinstance_no_disk_io_even_via_hasattr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def _fail_sha256_file(*args, **kwargs):
        raise AssertionError("sha256_file must not be called during isinstance(emb, TextEmbedder)")

    monkeypatch.setattr(fingerprint_mod, "sha256_file", _fail_sha256_file)
    monkeypatch.setattr(embedder_mod, "sha256_file", _fail_sha256_file)
    monkeypatch.setattr(onnx_embedder_mod, "sha256_file", _fail_sha256_file)

    proto_members = getattr(typing, "get_protocol_members", lambda cls: cls.__protocol_attrs__)(TextEmbedder)
    assert "model_fingerprint" not in proto_members

    def _assert_no_io_protocol_check(emb: Any) -> None:
        assert isinstance(emb, TextEmbedder)
        # Simulate Python 3.10/3.11 @runtime_checkable isinstance() which uses hasattr()
        for attr in proto_members:
            assert hasattr(emb, attr)

    # 1. PyTorch PicoIntentEmbedder with weights_path + sp_model_path (no precomputed hashes, CWD-independent)
    cfg = _make_tiny_config(64)
    weights_file = tmp_path / "lazy.safetensors"
    save_file(PicoIntentModel(cfg).state_dict(), str(weights_file))
    sp_dummy = tmp_path / "dummy.sp"
    sp_dummy.write_bytes(b"dummy-sp-bytes")

    pt_lazy = PicoIntentEmbedder(
        model=PicoIntentModel(cfg),
        sp_processor=_DummySP(),
        maxlen=64,
        strip_spaces=True,
        weights_path=weights_file,
        sp_model_path=sp_dummy,
    )
    assert pt_lazy._cached_file_weights_sha256 is None
    assert pt_lazy._cached_tokenizer_digest is None
    _assert_no_io_protocol_check(pt_lazy)
    assert pt_lazy._cached_file_weights_sha256 is None
    assert pt_lazy._cached_tokenizer_digest is None

    # 2. PyTorch PicoIntentEmbedder.from_pretrained (CWD-independent)
    repo_sp = Path(__file__).resolve().parents[1] / "models" / "pico_intent_ja_sp.model"
    if repo_sp.exists():
        pt_pretrained = PicoIntentEmbedder.from_pretrained(
            sp_model_path=repo_sp,
            weights_path=weights_file,
            config_dict=cfg.to_dict(),
            maxlen=64,
            strip_spaces=True,
        )
        assert pt_pretrained._cached_file_weights_sha256 is None
        assert pt_pretrained._cached_tokenizer_digest is None
        _assert_no_io_protocol_check(pt_pretrained)
        assert pt_pretrained._cached_file_weights_sha256 is None
        assert pt_pretrained._cached_tokenizer_digest is None

    # 3. ONNX OnnxPicoIntentEmbedder without weights_sha256 or tokenizer_sha256
    if pytest.importorskip("onnxruntime", reason="onnxruntime required") and pytest.importorskip("onnx", reason="onnx required"):
        onnx_path = tmp_path / "lazy.onnx"
        export_pico_intent_onnx_fp32(pt_lazy, onnx_path)
        ort_lazy = OnnxPicoIntentEmbedder(
            onnx_path=onnx_path,
            sp_processor=_DummySP(),
            maxlen=64,
            strip_spaces=True,
            sp_model_path=sp_dummy,
        )
        assert ort_lazy._cached_weights_sha256 is None
        assert ort_lazy._cached_tokenizer_digest is None
        _assert_no_io_protocol_check(ort_lazy)
        assert ort_lazy._cached_weights_sha256 is None
        assert ort_lazy._cached_tokenizer_digest is None


def test_model_fingerprint_file_path_independence_and_missing_file(tmp_path: Path):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    cfg = _make_tiny_config(64)
    state = PicoIntentModel(cfg).state_dict()
    w_a = dir_a / "model_alpha.safetensors"
    w_b = dir_b / "model_beta.safetensors"
    save_file(state, str(w_a))
    save_file(state, str(w_b))

    repo_sp = Path("models/pico_intent_ja_sp.model")
    if repo_sp.exists():
        sp_bytes = repo_sp.read_bytes()
        sp_a = dir_a / "sp_one.model"
        sp_b = dir_b / "sp_two.model"
        sp_a.write_bytes(sp_bytes)
        sp_b.write_bytes(sp_bytes)

        fp_a = compute_model_fingerprint_from_files(
            w_a, sp_a, variant="pytorch_fp32", embedding_size=64, strip_spaces=False, maxlen=128
        )
        fp_b = compute_model_fingerprint_from_files(
            w_b, sp_b, variant="pytorch_fp32", embedding_size=64, strip_spaces=False, maxlen=128
        )
        assert fp_a == fp_b

        emb_a = PicoIntentEmbedder.from_pretrained(sp_a, w_a, config_dict=cfg.to_dict())
        emb_b = PicoIntentEmbedder.from_pretrained(sp_b, w_b, config_dict=cfg.to_dict())
        assert emb_a.model_fingerprint == emb_b.model_fingerprint == fp_a

        sp_proc = spm.SentencePieceProcessor(model_file=str(sp_a))
        assert fingerprint_mod.sha256_bytes(sp_proc.serialized_model_proto()) == fingerprint_mod.sha256_file(sp_a)
    else:
        sp_a = dir_a / "sp_one.model"
        sp_b = dir_b / "sp_two.model"
        sp_a.write_bytes(b"dummy-sp-proto")
        sp_b.write_bytes(b"dummy-sp-proto")
        fp_a = compute_model_fingerprint_from_files(
            w_a, sp_a, variant="pytorch_fp32", embedding_size=64, strip_spaces=False, maxlen=128
        )
        fp_b = compute_model_fingerprint_from_files(
            w_b, sp_b, variant="pytorch_fp32", embedding_size=64, strip_spaces=False, maxlen=128
        )
        assert fp_a == fp_b

    with pytest.raises(FileNotFoundError):
        compute_model_fingerprint_from_files(
            tmp_path / "missing.safetensors",
            sp_a,
            variant="pytorch_fp32",
            embedding_size=64,
            strip_spaces=False,
            maxlen=128,
        )


def test_model_fingerprint_in_memory_pytorch_detects_weight_change():
    emb = _make_tiny_embedder(seed=7, embedding_size=64)
    fp1 = emb.model_fingerprint
    fp2 = emb.model_fingerprint
    assert fp1 == fp2

    # Mutate a single weight element in place
    with torch.no_grad():
        first_param = next(emb.model.parameters())
        first_param.view(-1)[0] += 0.123
    fp_mutated = emb.model_fingerprint
    assert fp_mutated != fp1

    # Contrastive fine-tuning changes fingerprint
    ft_emb, _ = contrastive_s1s2_finetune(
        emb,
        SAMPLE_S1_PROFILES,
        SAMPLE_S2_BOUNDARY,
        S1S2DreamingConfig(epochs=2, use_adapter=False),
    )
    assert ft_emb.model_fingerprint != fp_mutated

    # ResidualBottleneckAdapter yields a distinct fingerprint
    adapter_emb = PicoIntentEmbedder(
        ResidualBottleneckAdapter(emb.model, rank=8, dropout=0.0),
        _DummySP(),
        maxlen=64,
        strip_spaces=True,
    )
    assert adapter_emb.model_fingerprint != fp_mutated


def test_model_fingerprint_invalid_args():
    valid_hex = "a" * 64
    with pytest.raises(ValueError):
        compute_model_fingerprint(valid_hex, valid_hex, "", 64, True, 64)
    with pytest.raises(ValueError):
        compute_model_fingerprint(valid_hex, valid_hex, "pytorch_fp32", 0, True, 64)
    with pytest.raises(ValueError):
        compute_model_fingerprint(valid_hex, valid_hex, "pytorch_fp32", 64, True, 0)
    with pytest.raises(ValueError):
        compute_model_fingerprint("not-hex", valid_hex, "pytorch_fp32", 64, True, 64)
    with pytest.raises(ValueError):
        compute_model_fingerprint(valid_hex, "short", "pytorch_fp32", 64, True, 64)


def test_guard_context_contract_unknown_keys_and_immutability():
    guards = [
        MaxCharLengthGuard(max_chars=500),
        RegexGuard("deictic_guard", [r"^これ"]),
        CodeOrMathGuard(),
        ContextPredicateGuard("strict_guard", lambda ctx: bool(ctx.get("strict_mode"))),
    ]
    ctx: GuardContext = {
        "has_tools": False,
        "has_attachments": False,
        "turns": 1,
        "strict_mode": False,
        "robot_state": {"holding": False},
        "state_age_ms": 12.5,
        "s2_reachable": True,
    }
    raw_ctx: Dict[str, Any] = dict(ctx)
    raw_ctx["custom_x"] = 123
    snapshot = copy.deepcopy(raw_ctx)

    for g in guards:
        res_none = g.check("こんにちは", None)
        res_empty = g.check("こんにちは", {})
        res_ctx = g.check("こんにちは", raw_ctx)
        assert not res_none.triggered
        assert not res_empty.triggered
        assert not res_ctx.triggered

    emb = _make_tiny_embedder(seed=8, embedding_size=64)
    router = System1System2Router(emb, SAMPLE_S1_PROFILES, SAMPLE_S2_BOUNDARY, guards=guards, tau_abs=0.10)
    router.route("こんにちは", context=raw_ctx)
    router.route("こんにちは", context=None)
    router.route("こんにちは", context={})
    assert raw_ctx == snapshot


def test_guard_rule_legacy_subclass_compatibility():
    class LegacyCustomGuard(GuardRule):
        name = "legacy_custom"

        def check(self, text: str, context: Optional[Dict[str, Any]] = None) -> GuardResult:
            if "危険" in text or (context and context.get("force_s2")):
                return GuardResult(triggered=True, reason=self.name)
            return GuardResult(triggered=False)

    emb = _make_tiny_embedder(seed=9, embedding_size=64)
    router = System1System2Router(
        emb,
        SAMPLE_S1_PROFILES,
        SAMPLE_S2_BOUNDARY,
        guards=[LegacyCustomGuard()],
        tau_abs=0.0,
        s2_margin=-1.0,
    )
    d1 = router.route("これは危険な操作です")
    assert d1.target == "SYSTEM_2"
    assert d1.reason == "legacy_custom"

    d2 = router.route("こんにちは", context={"force_s2": True})
    assert d2.target == "SYSTEM_2"
    assert d2.reason == "legacy_custom"
