"""Standalone OpenAI & llama.cpp (llama-server) Compatible S1/S2 Routing Proxy.

Exposes /v1/chat/completions, /v1/models, and /health.
Routes SYSTEM_1 queries to a local llama.cpp / vLLM OpenAI-compatible server
and SYSTEM_2 queries to a frontier / strong OpenAI-compatible upstream, with
optional [ESCALATE] 2-stage fallback for non-streaming responses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..router import RouteDecision, System1System2Router
from .litellm_hook import extract_last_user_text


@dataclass
class UpstreamEndpoint:
    """OpenAI-compatible backend (e.g., llama-server, vLLM, or cloud API)."""

    base_url: str  # e.g. "http://127.0.0.1:8081/v1" (llama-server)
    model: str  # e.g. "qwen2.5-7b-instruct" or "gpt-4.1"
    api_key: str = "dummy"


class OpenAICompatRouterProxy:
    """Framework-agnostic OpenAI/llama.cpp request resolver with [ESCALATE] fallback."""

    ESCALATE_TOKEN = "[ESCALATE]"

    def __init__(
        self,
        router: System1System2Router,
        s1_upstream: UpstreamEndpoint,
        s2_upstream: UpstreamEndpoint,
        virtual_model: str = "auto-s1s2",
        max_s1_turns: int = 4,
    ):
        self.router = router
        self.s1_upstream = s1_upstream
        self.s2_upstream = s2_upstream
        self.virtual_model = virtual_model
        self.max_s1_turns = max_s1_turns

    def resolve_request(self, payload: Dict[str, Any]) -> tuple[UpstreamEndpoint, Dict[str, Any], RouteDecision]:
        """Decide upstream endpoint and rewrite model name for an OpenAI chat payload."""
        messages = payload.get("messages") or []
        last_text, has_non_text = extract_last_user_text(messages)
        ctx = {
            "has_tools": bool(payload.get("tools") or payload.get("functions")),
            "has_attachments": has_non_text,
            "turns": len(messages),
        }
        if len(messages) > self.max_s1_turns:
            dec = RouteDecision(target="SYSTEM_2", reason="max_s1_turns_exceeded")
        else:
            dec = self.router.route(last_text, context=ctx)
        upstream = self.s1_upstream if dec.target == "SYSTEM_1" else self.s2_upstream
        forwarded = dict(payload)
        forwarded["model"] = upstream.model
        return upstream, forwarded, dec

    @classmethod
    def should_escalate_response(cls, response_json: Dict[str, Any]) -> bool:
        """Detect 2-stage self-escalation ([ESCALATE] prefix) from a System 1 response."""
        choices = response_json.get("choices") or []
        if not choices:
            return False
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").lstrip()
        return content.startswith(cls.ESCALATE_TOKEN)


def create_fastapi_proxy_app(proxy: OpenAICompatRouterProxy) -> Any:
    """Build a ready-to-run FastAPI OpenAI/llama.cpp-compatible proxy app.

    Requires optional dependencies: `pip install fastapi uvicorn httpx`.
    """
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    import httpx

    app = FastAPI(title="Pico-S1S2 OpenAI / llama.cpp Compatible Router Proxy")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "virtual_model": proxy.virtual_model}

    @app.get("/v1/models")
    async def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {"id": proxy.virtual_model, "object": "model", "owned_by": "pico-s1s2-router"},
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        payload = await request.json()
        upstream, forwarded, dec = proxy.resolve_request(payload)
        route_headers = {
            "X-Pico-Route-Target": dec.target,
            "X-Pico-Route-Reason": dec.reason,
            "X-Pico-Route-Latency-Ms": f"{dec.latency_ms:.2f}",
        }

        is_stream = bool(forwarded.get("stream", False))
        url = f"{upstream.base_url.rstrip('/')}/chat/completions"
        req_headers = {"Authorization": f"Bearer {upstream.api_key}", "Content-Type": "application/json"}

        if is_stream:
            async def _stream_gen():
                async with httpx.AsyncClient(timeout=120.0) as client:
                    async with client.stream("POST", url, json=forwarded, headers=req_headers) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk

            return StreamingResponse(_stream_gen(), media_type="text/event-stream", headers=route_headers)

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=forwarded, headers=req_headers)
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
            body = resp.json()

            # 2-stage fallback: if S1 emits [ESCALATE], transparently retry on S2
            if dec.target == "SYSTEM_1" and proxy.should_escalate_response(body):
                s2_payload = dict(payload)
                s2_payload["model"] = proxy.s2_upstream.model
                s2_url = f"{proxy.s2_upstream.base_url.rstrip('/')}/chat/completions"
                s2_headers = {
                    "Authorization": f"Bearer {proxy.s2_upstream.api_key}",
                    "Content-Type": "application/json",
                }
                s2_resp = await client.post(s2_url, json=s2_payload, headers=s2_headers)
                if s2_resp.status_code >= 400:
                    raise HTTPException(status_code=s2_resp.status_code, detail=s2_resp.text)
                route_headers["X-Pico-Route-Target"] = "SYSTEM_2"
                route_headers["X-Pico-Route-Reason"] = "s1_self_escalate_fallback"
                return JSONResponse(content=s2_resp.json(), headers=route_headers)

            return JSONResponse(content=body, headers=route_headers)

    return app
