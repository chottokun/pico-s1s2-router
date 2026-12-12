"""Drop-in LiteLLM Proxy CustomLogger hook with cartridge hot-reload & telemetry logging.

Usage in LiteLLM config.yaml:
    litellm_settings:
      callbacks:
        - pico_s1s2_router.integrations.litellm_hook.proxy_handler_instance
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..cartridge import load_s1s2_cartridge
from ..guards import (
    CodeOrMathGuard,
    ContextPredicateGuard,
    DefaultPiiSanitizer,
    GuardRule,
    MaxCharLengthGuard,
    RegexGuard,
)
from ..router import System1System2Router

try:
    from litellm.integrations.custom_logger import CustomLogger as _BaseLogger
except ImportError:  # Allows offline testing without litellm installed
    class _BaseLogger:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass


def extract_last_user_text(messages: Sequence[Dict[str, Any]]) -> tuple[str, bool]:
    """Extract the latest user utterance and detect multimodal/file parts."""
    has_non_text = False
    last_text = ""
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            last_text = content
        elif isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                else:
                    has_non_text = True
            last_text = "\n".join(parts)
        else:
            last_text = str(content)
    return last_text, has_non_text


class PicoS1S2LiteLLMHook(_BaseLogger):
    """LiteLLM Proxy async_pre_call_hook for ultra-low-latency S1/S2 model routing."""

    def __init__(
        self,
        router: Optional[System1System2Router] = None,
        cartridge_dir: Optional[str | Path] = None,
        virtual_model: str = "auto-s1s2",
        s1_model: str = "s1-local-fast",
        s2_model: str = "s2-frontier",
        max_s1_turns: int = 4,
        telemetry_jsonl: Optional[str | Path] = None,
        sanitize_telemetry: bool = True,
    ):
        super().__init__()
        self.cartridge_dir = Path(cartridge_dir) if cartridge_dir else None
        self._cartridge_mtime: float = 0.0
        self.virtual_model = virtual_model
        self.s1_model = s1_model
        self.s2_model = s2_model
        self.max_s1_turns = max_s1_turns
        self.telemetry_jsonl = Path(telemetry_jsonl) if telemetry_jsonl else None
        self._pii_sanitizer = DefaultPiiSanitizer() if sanitize_telemetry else None

        if router is not None:
            self.router = router
        else:
            if self.cartridge_dir is None:
                env_dir = os.environ.get("PICO_CARTRIDGE_DIR")
                if env_dir:
                    self.cartridge_dir = Path(env_dir)
                elif Path("./out_s1s2_cartridge/cartridge.json").exists():
                    self.cartridge_dir = Path("./out_s1s2_cartridge")
            if self.cartridge_dir is not None:
                self.router = self._load_from_cartridge(self.cartridge_dir)
            else:
                raise ValueError("Either router or cartridge_dir must be provided (or set PICO_CARTRIDGE_DIR).")

    def _default_proxy_guards(self) -> list[GuardRule]:
        return [
            ContextPredicateGuard(
                "tools_or_multiturn_guard",
                lambda c: bool(
                    c.get("has_tools")
                    or c.get("has_attachments")
                    or int(c.get("turns", 1)) > self.max_s1_turns
                ),
            ),
        ]

    def _load_from_cartridge(self, cdir: Path) -> System1System2Router:
        meta_path = cdir / "cartridge.json"
        self._cartridge_mtime = meta_path.stat().st_mtime if meta_path.exists() else 0.0
        router, _ = load_s1s2_cartridge(cdir, extra_guards=self._default_proxy_guards())
        return router

    def maybe_hot_reload(self) -> bool:
        """Reload cartridge automatically if Nightly Dreaming updated cartridge.json."""
        if self.cartridge_dir is None:
            return False
        meta_path = self.cartridge_dir / "cartridge.json"
        if not meta_path.exists():
            return False
        mtime = meta_path.stat().st_mtime
        if mtime > self._cartridge_mtime:
            self.router = self._load_from_cartridge(self.cartridge_dir)
            return True
        return False

    def _log_decision(self, text: str, target: str, reason: str, selected_model: str, latency_ms: float) -> None:
        if self.telemetry_jsonl is None:
            return
        self.telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.time(),
            "text": (self._pii_sanitizer.sanitize(text) if self._pii_sanitizer else text)[:500],
            "target": target,
            "reason": reason,
            "selected_model": selected_model,
            "latency_ms": round(latency_ms, 3),
        }
        with self.telemetry_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: Dict[str, Any],
        call_type: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Rewrite data['model'] from virtual_model to s1_model or s2_model."""
        if data.get("model") != self.virtual_model:
            return data

        self.maybe_hot_reload()
        messages = data.get("messages") or []
        last_text, has_non_text = extract_last_user_text(messages)
        ctx = {
            "has_tools": bool(data.get("tools") or data.get("functions")),
            "has_attachments": has_non_text,
            "turns": len(messages),
        }
        dec = self.router.route(last_text, context=ctx)
        selected = self.s1_model if dec.target == "SYSTEM_1" else self.s2_model
        data["model"] = selected
        self._log_decision(last_text, dec.target, dec.reason, selected, dec.latency_ms)
        return data


class _LazyPicoS1S2LiteLLMHook(_BaseLogger):
    """Lazy CustomLogger instance for LiteLLM callbacks; loads cartridge on first use."""

    def __init__(self) -> None:
        super().__init__()
        self._instance: Optional[PicoS1S2LiteLLMHook] = None

    def _get_instance(self) -> PicoS1S2LiteLLMHook:
        if self._instance is None:
            self._instance = PicoS1S2LiteLLMHook()
        return self._instance

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: Dict[str, Any],
        call_type: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return await self._get_instance().async_pre_call_hook(
            user_api_key_dict, cache, data, call_type, **kwargs
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_instance(), name)


proxy_handler_instance = _LazyPicoS1S2LiteLLMHook()
