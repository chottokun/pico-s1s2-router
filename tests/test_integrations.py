"""Unit tests for LiteLLM Proxy hook and OpenAI / llama.cpp compatible router proxy."""

import asyncio
import json
from pathlib import Path

from pico_s1s2_router import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    MaxCharLengthGuard,
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentModel,
    RegexGuard,
    System1System2Router,
)
from pico_s1s2_router.integrations import (
    OpenAICompatRouterProxy,
    PicoS1S2LiteLLMHook,
    UpstreamEndpoint,
)


class _DummySP:
    def encode(self, text: str):
        return [(ord(c) % 250) + 3 for c in text] or [2]

    def eos_id(self) -> int:
        return 2


def _make_router() -> System1System2Router:
    cfg = PicoIntentConfig(
        vocab_size=256,
        projections=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        embedding_size=64,
    )
    model = PicoIntentModel(cfg).eval()
    emb = PicoIntentEmbedder(model=model, sp_processor=_DummySP(), maxlen=64, strip_spaces=True)
    profiles = [
        {
            "profile_id": "simple_summary",
            "description_ja": "短い文章を要約する",
            "examples_ja": ["このメモを3行で要約して", "要点を箇条書きにして"],
        }
    ]
    guards = [
        MaxCharLengthGuard(max_chars=300),
        RegexGuard("deictic", [r"(さっきの|これと同じ)"]),
        CodeOrMathGuard(),
        ContextPredicateGuard("tools_or_attach", lambda c: bool(c.get("has_tools") or c.get("has_attachments"))),
    ]
    return System1System2Router(
        embedder=emb,
        s1_profiles=profiles,
        s2_boundary_examples=["社内データベースを検索して"],
        guards=guards,
        wb=0.50,
        tau_abs=-1.0,
        s2_margin=-1.0,
    )


def test_litellm_hook_routing_and_passthrough(tmp_path: Path):
    router = _make_router()
    log_path = tmp_path / "route_telemetry.jsonl"
    hook = PicoS1S2LiteLLMHook(
        router=router,
        virtual_model="auto-s1s2",
        s1_model="s1-local-fast",
        s2_model="s2-frontier",
        telemetry_jsonl=log_path,
    )

    # 1. Explicit model is untouched
    explicit = {"model": "gpt-4o", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]}
    out_explicit = asyncio.run(hook.async_pre_call_hook(None, None, explicit, "completion"))
    assert out_explicit["model"] == "gpt-4o"

    # 2. Virtual model S1 query routes to s1-local-fast
    s1_req = {"model": "auto-s1s2", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]}
    out_s1 = asyncio.run(hook.async_pre_call_hook(None, None, s1_req, "completion"))
    assert out_s1["model"] == "s1-local-fast"

    # 3. Tool-calling query escalates to s2-frontier via context guard
    s2_req = {
        "model": "auto-s1s2",
        "messages": [{"role": "user", "content": "このメモを3行で要約して"}],
        "tools": [{"type": "function", "function": {"name": "search_db"}}],
    }
    out_s2 = asyncio.run(hook.async_pre_call_hook(None, None, s2_req, "completion"))
    assert out_s2["model"] == "s2-frontier"

    # 4. Telemetry JSONL written cleanly
    lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2 and lines[0]["selected_model"] == "s1-local-fast" and lines[1]["selected_model"] == "s2-frontier"


def test_openai_llamacpp_proxy_resolve_and_escalate():
    router = _make_router()
    s1 = UpstreamEndpoint(base_url="http://127.0.0.1:8081/v1", model="local-llama-cpp")
    s2 = UpstreamEndpoint(base_url="https://api.example.com/v1", model="frontier-s2")
    proxy = OpenAICompatRouterProxy(router=router, s1_upstream=s1, s2_upstream=s2)

    # S1 -> llama-server
    ep, fwd, dec = proxy.resolve_request(
        {"model": "auto-s1s2", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]}
    )
    assert ep.base_url == "http://127.0.0.1:8081/v1"
    assert fwd["model"] == "local-llama-cpp"
    assert dec.target == "SYSTEM_1"

    # Code block -> S2 frontier
    ep2, fwd2, dec2 = proxy.resolve_request(
        {"model": "auto-s1s2", "messages": [{"role": "user", "content": "```python\nprint(1)\n```"}]}
    )
    assert ep2.base_url == "https://api.example.com/v1"
    assert fwd2["model"] == "frontier-s2"
    assert dec2.target == "SYSTEM_2" and dec2.reason == "code_or_math_guard"

    # [ESCALATE] 2-stage fallback detection
    assert proxy.should_escalate_response({"choices": [{"message": {"content": "[ESCALATE] 社内DB検索が必要"}}]}) is True
    assert proxy.should_escalate_response({"choices": [{"message": {"content": "通常の回答です"}}]}) is False


def test_litellm_hook_pii_sanitized_telemetry(tmp_path: Path):
    router = _make_router()
    log_path = tmp_path / "pii_telemetry.jsonl"
    hook = PicoS1S2LiteLLMHook(
        router=router,
        virtual_model="auto-s1s2",
        s1_model="s1-local-fast",
        s2_model="s2-frontier",
        telemetry_jsonl=log_path,
        sanitize_telemetry=True,
    )
    req = {
        "model": "auto-s1s2",
        "messages": [{"role": "user", "content": "EMP-12345のtanaka@example.comと03-1234-5678を要約して"}],
    }
    asyncio.run(hook.async_pre_call_hook(None, None, req, "completion"))
    rec = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert "tanaka@example.com" not in rec["text"]
    assert "03-1234-5678" not in rec["text"]
    assert "EMP-12345" not in rec["text"]
    assert "<EMAIL>" in rec["text"] and "<PHONE>" in rec["text"] and "<ID>" in rec["text"]


def test_openai_proxy_max_s1_turns_escalation():
    router = _make_router()
    s1 = UpstreamEndpoint(base_url="http://127.0.0.1:8081/v1", model="local-llama-cpp")
    s2 = UpstreamEndpoint(base_url="https://api.example.com/v1", model="frontier-s2")
    proxy = OpenAICompatRouterProxy(router=router, s1_upstream=s1, s2_upstream=s2, max_s1_turns=2)
    ep, fwd, dec = proxy.resolve_request(
        {
            "model": "auto-s1s2",
            "messages": [
                {"role": "user", "content": "こんにちは"},
                {"role": "assistant", "content": "こんにちは"},
                {"role": "user", "content": "このメモを3行で要約して"},
            ],
        }
    )
    assert ep.base_url == "https://api.example.com/v1"
    assert fwd["model"] == "frontier-s2"
    assert dec.target == "SYSTEM_2" and dec.reason == "max_s1_turns_exceeded"


def test_openai_proxy_respects_virtual_model():
    router = _make_router()
    s1 = UpstreamEndpoint(base_url="http://127.0.0.1:8081/v1", model="local-llama-cpp")
    s2 = UpstreamEndpoint(base_url="https://api.example.com/v1", model="frontier-s2")
    proxy = OpenAICompatRouterProxy(router=router, s1_upstream=s1, s2_upstream=s2, virtual_model="auto-s1s2")

    # Explicit non-virtual model passes through without router invocation
    ep_exp, fwd_exp, dec_exp = proxy.resolve_request(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]}
    )
    assert ep_exp.base_url == "https://api.example.com/v1"
    assert fwd_exp["model"] == "gpt-4o"
    assert dec_exp.target == "SYSTEM_2" and dec_exp.reason == "explicit_model"

    # Explicit S1 upstream model routes to S1 directly
    ep_s1, fwd_s1, dec_s1 = proxy.resolve_request(
        {"model": "local-llama-cpp", "messages": [{"role": "user", "content": "```python\nprint(1)\n```"}]}
    )
    assert ep_s1.base_url == "http://127.0.0.1:8081/v1"
    assert fwd_s1["model"] == "local-llama-cpp"
    assert dec_s1.target == "SYSTEM_1" and dec_s1.reason == "explicit_model"


def test_openai_proxy_fastapi_http_routes_and_escalate(monkeypatch):
    import pytest

    fastapi = pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from pico_s1s2_router.integrations import create_fastapi_proxy_app
    from pico_s1s2_router.integrations import openai_proxy as proxy_mod

    router = _make_router()
    s1 = UpstreamEndpoint(base_url="http://s1.local/v1", model="local-llama-cpp")
    s2 = UpstreamEndpoint(base_url="http://s2.remote/v1", model="frontier-s2")
    proxy = OpenAICompatRouterProxy(router=router, s1_upstream=s1, s2_upstream=s2)
    app = create_fastapi_proxy_app(proxy)

    calls: list[tuple[str, dict]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append((str(request.url), body))
        if body.get("stream"):
            sse_payload = (
                b'data: {"choices":[{"delta":{"content":"chunk1"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"chunk2"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_payload,
            )
        user_text = body["messages"][-1]["content"]
        if str(request.url).startswith("http://s1.local/v1"):
            if "ESCALATE_ME" in user_text:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "[ESCALATE] need S2"}}]},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "s1-ok"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "s2-ok"}}]},
        )

    transport = httpx.MockTransport(mock_handler)
    real_async_client = httpx.AsyncClient

    class _MockAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(proxy_mod.httpx, "AsyncClient", _MockAsyncClient)
    assert fastapi is not None

    with TestClient(app) as client:
        # Health and models
        assert client.get("/health").status_code == 200
        models = client.get("/v1/models").json()
        assert models["data"][0]["id"] == "auto-s1s2"

        # 1. S1 route (must NOT be HTTP 422)
        r_s1 = client.post(
            "/v1/chat/completions",
            json={"model": "auto-s1s2", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]},
        )
        assert r_s1.status_code == 200
        assert r_s1.headers["X-Pico-Route-Target"] == "SYSTEM_1"
        assert r_s1.json()["choices"][0]["message"]["content"] == "s1-ok"
        assert calls[-1][0] == "http://s1.local/v1/chat/completions"
        assert calls[-1][1]["model"] == "local-llama-cpp"

        # 2. S2 route (code guard)
        r_s2 = client.post(
            "/v1/chat/completions",
            json={"model": "auto-s1s2", "messages": [{"role": "user", "content": "```python\nprint(1)\n```"}]},
        )
        assert r_s2.status_code == 200
        assert r_s2.headers["X-Pico-Route-Target"] == "SYSTEM_2"
        assert r_s2.json()["choices"][0]["message"]["content"] == "s2-ok"
        assert calls[-1][0] == "http://s2.remote/v1/chat/completions"
        assert calls[-1][1]["model"] == "frontier-s2"

        # 3. [ESCALATE] 2-stage fallback: S1 -> [ESCALATE] -> S2
        calls.clear()
        r_esc = client.post(
            "/v1/chat/completions",
            json={"model": "auto-s1s2", "messages": [{"role": "user", "content": "このメモを3行で要約して ESCALATE_ME"}]},
        )
        assert r_esc.status_code == 200
        assert r_esc.headers["X-Pico-Route-Target"] == "SYSTEM_2"
        assert r_esc.headers["X-Pico-Route-Reason"] == "s1_self_escalate_fallback"
        assert r_esc.json()["choices"][0]["message"]["content"] == "s2-ok"
        assert [c[0] for c in calls] == [
            "http://s1.local/v1/chat/completions",
            "http://s2.remote/v1/chat/completions",
        ]

        # 4. Explicit non-virtual model passthrough
        r_exp = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "このメモを3行で要約して"}]},
        )
        assert r_exp.status_code == 200
        assert r_exp.headers["X-Pico-Route-Reason"] == "explicit_model"
        assert calls[-1][1]["model"] == "gpt-4o"

        # 5. Streaming SSE response (stream=True)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "auto-s1s2", "stream": True, "messages": [{"role": "user", "content": "このメモを3行で要約して"}]},
        ) as r_stream:
            assert r_stream.status_code == 200
            assert r_stream.headers["content-type"].startswith("text/event-stream")
            assert r_stream.headers["X-Pico-Route-Target"] == "SYSTEM_1"
            chunks = "".join(r_stream.iter_text())
            assert "chunk1" in chunks and "chunk2" in chunks and "[DONE]" in chunks


def test_litellm_lazy_callback_instance_not_loaded_on_import(monkeypatch):
    import importlib
    import inspect
    import sys

    from pico_s1s2_router.integrations import litellm_hook

    # Reload in an environment where cartridge loading would fail if called eagerly on import
    monkeypatch.setenv("PICO_CARTRIDGE_DIR", "/nonexistent/cartridge/path")
    mod = importlib.reload(litellm_hook)

    assert hasattr(mod, "proxy_handler_instance")
    inst = mod.proxy_handler_instance
    assert not inspect.isclass(inst)
    assert isinstance(inst, mod._BaseLogger)
    assert inst._instance is None

    # Also verify fresh import does not trigger load_s1s2_cartridge
    called = False

    def _fail_load(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("load_s1s2_cartridge must not be called on module import")

    monkeypatch.setattr("pico_s1s2_router.cartridge.load_s1s2_cartridge", _fail_load)
    sys.modules.pop("pico_s1s2_router.integrations.litellm_hook", None)
    reloaded = importlib.import_module("pico_s1s2_router.integrations.litellm_hook")
    assert called is False
    assert reloaded.proxy_handler_instance._instance is None
