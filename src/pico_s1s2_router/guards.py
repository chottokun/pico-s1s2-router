import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Mapping, Optional, Pattern, TypedDict


class GuardContext(TypedDict, total=False):
    """Documented optional context keys accepted by GuardRule.check() and routers.

    Contract:
        - Callers may pass any `Mapping[str, Any]` (including plain `dict` or `GuardContext`).
        - Guards MUST ignore unknown keys (use `.get()`, never raise `KeyError` on missing keys).
        - `context=None` is equivalent to an empty mapping `{}`.
        - Guards MUST treat `context` as read-only and MUST NOT mutate it in place.
    """

    # Current pico-s1s2-router proxy/runtime keys
    has_tools: bool
    has_attachments: bool
    turns: int
    strict_mode: bool

    # Reserved Physical AI / future shared-core keys (ignored by default s1s2 guards)
    robot_state: Mapping[str, bool]
    state_age_ms: float
    s2_reachable: bool


@dataclass
class GuardResult:
    triggered: bool
    reason: str = "ok"


class GuardRule:
    """Base class for deterministic pre-routing guards (always escalate to SYSTEM_2)."""

    name: str = "guard"

    def check(self, text: str, context: Optional[Mapping[str, Any]] = None) -> GuardResult:
        raise NotImplementedError


class MaxCharLengthGuard(GuardRule):
    """Escalate long inputs exceeding lightweight model context capacity."""

    def __init__(self, max_chars: int = 600, name: str = "max_length_guard"):
        self.max_chars = max_chars
        self.name = name

    def check(self, text: str, context: Optional[Mapping[str, Any]] = None) -> GuardResult:
        if len(text) > self.max_chars:
            return GuardResult(triggered=True, reason=self.name)
        return GuardResult(triggered=False)


class RegexGuard(GuardRule):
    """Escalate inputs matching any deterministic regex pattern (deictics, multi-step, high-risk)."""

    def __init__(self, name: str, patterns: Iterable[str]):
        self.name = name
        self.patterns: List[str] = list(patterns)
        self._compiled: List[Pattern[str]] = [re.compile(p) for p in self.patterns]

    def check(self, text: str, context: Optional[Mapping[str, Any]] = None) -> GuardResult:
        if any(r.search(text) for r in self._compiled):
            return GuardResult(triggered=True, reason=self.name)
        return GuardResult(triggered=False)


class CodeOrMathGuard(GuardRule):
    """Escalate queries containing fenced code blocks, LaTeX math, or structured diffs."""

    def __init__(self, name: str = "code_or_math_guard"):
        self.name = name
        self._re = re.compile(r"(```|\$\$|\\begin\{|def\s+\w+\(|class\s+\w+[:\(]|SELECT\s+.+\s+FROM)", re.IGNORECASE)

    def check(self, text: str, context: Optional[Mapping[str, Any]] = None) -> GuardResult:
        if self._re.search(text):
            return GuardResult(triggered=True, reason=self.name)
        return GuardResult(triggered=False)


class ContextPredicateGuard(GuardRule):
    """Escalate when runtime metadata/context requires System 2 (e.g., attachments, strict mode)."""

    def __init__(self, name: str, predicate: Callable[[Mapping[str, Any]], bool]):
        self.name = name
        self.predicate = predicate

    def check(self, text: str, context: Optional[Mapping[str, Any]] = None) -> GuardResult:
        if context and self.predicate(context):
            return GuardResult(triggered=True, reason=self.name)
        return GuardResult(triggered=False)


class DefaultPiiSanitizer:
    """Lightweight regex PII masking applied before Nightly Dreaming log ingestion.

    Uses ASCII-safe boundaries so Japanese particles adjacent to IDs/phones are handled cleanly.
    """

    _EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    _PHONE_RE = re.compile(r"(?<!\d)0\d{1,4}-\d{1,4}-\d{3,4}(?!\d)")
    _ID_RE = re.compile(r"(?<![A-Za-z0-9])(?:EMP|CUST|USER|ORD|REQ)-?\d{4,}(?!\d)", re.IGNORECASE)

    def sanitize(self, text: str) -> str:
        t = self._EMAIL_RE.sub("<EMAIL>", text)
        t = self._PHONE_RE.sub("<PHONE>", t)
        t = self._ID_RE.sub("<ID>", t)
        return t
