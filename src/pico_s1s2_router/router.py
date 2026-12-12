import time
import unicodedata
from dataclasses import dataclass
from typing import Any, List, Literal, Mapping, Optional, Sequence

import bm25s
import numpy as np

from .guards import GuardRule
from .lexical import char_ngrams
from .protocols import TextEmbedder

RouteTarget = Literal["SYSTEM_1", "SYSTEM_2"]


@dataclass
class RouteDecision:
    target: RouteTarget
    reason: str
    matched_s1_profile: Optional[str] = None
    score_s1: float = 0.0
    score_s2: float = 0.0
    margin: float = 0.0
    latency_ms: float = 0.0


class System1System2Router:
    """Generic Asymmetric Binary Cognitive Router (SYSTEM_1 vs SYSTEM_2).

    - SYSTEM_1 lane: Multi-profile Mean prototypes (dense) + MaxP char n-gram BM25s.
    - SYSTEM_2 boundary lane: MaxP suppression bank (dense + BM25s) for deceptive/hard queries.
    - Pre-routing guards: Deterministic rules escalating directly to SYSTEM_2 at zero ML cost.
    - Safety-first gate: Routes to SYSTEM_1 only when score_s1 >= tau_abs and
      (score_s1 - score_s2) >= s2_margin; otherwise falls back to SYSTEM_2.
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        s1_profiles: List[dict],
        s2_boundary_examples: List[str],
        guards: Optional[Sequence[GuardRule]] = None,
        wb: float = 0.50,
        tau_abs: float = 0.20,
        s2_margin: float = 0.00,
    ):
        self.embedder = embedder
        self.s1_profiles = s1_profiles
        self.s2_boundary_examples = list(s2_boundary_examples)
        self.guards: List[GuardRule] = list(guards) if guards is not None else []
        self.wb = float(wb)
        self.tau_abs = float(tau_abs)
        self.s2_margin = float(s2_margin)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Rebuild dense Mean prototypes, Hard-S2 bank vectors, and BM25s lexical index."""
        self.profile_ids = [p["profile_id"] for p in self.s1_profiles]
        c_means: List[np.ndarray] = []
        lex_docs: List[List[str]] = []
        lex_labels: List[int] = []

        for idx, prof in enumerate(self.s1_profiles):
            texts = [prof["description_ja"]] + list(prof.get("examples_ja", []))
            vecs = self.embedder.encode_numpy(texts)
            m = vecs.mean(axis=0)
            m /= np.linalg.norm(m) + 1e-12
            c_means.append(m)
            for t in texts:
                lex_docs.append(char_ngrams(t))
                lex_labels.append(idx)

        self.C_mean = (
            np.vstack(c_means)
            if c_means
            else np.zeros((0, getattr(self.embedder, 'embedding_size', 1024)), dtype=np.float32)
        )
        self.s2_cls_idx = len(self.s1_profiles)
        for t in self.s2_boundary_examples:
            lex_docs.append(char_ngrams(t))
            lex_labels.append(self.s2_cls_idx)

        if self.s2_boundary_examples:
            self.s2_vecs = self.embedder.encode_numpy(self.s2_boundary_examples)
        else:
            self.s2_vecs = np.zeros((0, self.C_mean.shape[1]), dtype=np.float32)

        self.lex_labels = np.array(lex_labels, dtype=np.int32)
        self.bm25 = bm25s.BM25(method="lucene")
        self.bm25.index(lex_docs, show_progress=False)

    def _encode_query(self, text: str) -> np.ndarray:
        if hasattr(self.embedder, "encode_one"):
            return self.embedder.encode_one(text)
        return self.embedder.encode_numpy([text])[0]

    def _validate_q_vec(self, q_vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(q_vec, dtype=np.float32)
        expected_dim = int(self.C_mean.shape[1])
        if arr.ndim != 1:
            raise ValueError(f"q_vec must be 1D of shape ({expected_dim},), got shape {arr.shape}")
        if arr.shape[0] != expected_dim:
            raise ValueError(f"q_vec dimension mismatch: expected {expected_dim}, got {arr.shape[0]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("q_vec must contain only finite values (no NaN or Inf)")
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            raise ValueError("q_vec must have non-zero L2 norm")
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(f"q_vec must be L2-normalized (got norm={norm:.6f}); use embedder.encode_one()")
        return arr

    def _validate_ngrams(self, ngrams: Sequence[str]) -> List[str]:
        if isinstance(ngrams, (str, bytes)):
            raise TypeError("ngrams must be a sequence of strings, not str/bytes")
        toks = list(ngrams)
        if not all(isinstance(t, str) for t in toks):
            raise TypeError("all elements of ngrams must be str")
        return toks

    def route(
        self,
        text: str,
        context: Optional[Mapping[str, Any]] = None,
    ) -> RouteDecision:
        """Route a query into SYSTEM_1 or SYSTEM_2 with deterministic guards and safety gate."""
        return self._route_core(text=text, q_vec=None, ngrams=None, context=context)

    def route_with_features(
        self,
        text: str,
        q_vec: np.ndarray,
        ngrams: Optional[Sequence[str]] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> RouteDecision:
        """Route using a precomputed L2-normalized query embedding (zero embedder calls).

        Equivalent to `route(text, context)` when `q_vec = embedder.encode_one(text)`
        and `ngrams` is `None` or `char_ngrams(text)`.
        """
        if q_vec is None:
            raise ValueError("q_vec is required for route_with_features(); use route() to encode internally.")
        validated_q = self._validate_q_vec(q_vec)
        validated_ngrams = self._validate_ngrams(ngrams) if ngrams is not None else None
        return self._route_core(
            text=text,
            q_vec=validated_q,
            ngrams=validated_ngrams,
            context=context,
        )

    def _route_core(
        self,
        text: str,
        q_vec: Optional[np.ndarray],
        ngrams: Optional[List[str]],
        context: Optional[Mapping[str, Any]],
    ) -> RouteDecision:
        t0 = time.perf_counter()

        # 0. Empty or non-lexical input fallback (safety-first -> SYSTEM_2)
        if not text or not text.strip() or not any(unicodedata.category(ch)[0] in ("L", "N") for ch in text):
            return RouteDecision(
                target="SYSTEM_2",
                reason="empty_or_invalid_input",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Deterministic Pre-Routing Guards (zero ML cost)
        for guard in self.guards:
            res = guard.check(text, context)
            if res.triggered:
                return RouteDecision(
                    target="SYSTEM_2",
                    reason=res.reason,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if not self.s1_profiles:
            return RouteDecision(
                target="SYSTEM_2",
                reason="no_s1_profiles",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. Lexical BM25s MaxP lane (S1 profiles vs S2 boundary bank)
        toks = char_ngrams(text) if ngrams is None else ngrams
        if not toks:
            return RouteDecision(
                target="SYSTEM_2",
                reason="empty_or_invalid_input",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        q_tok = [toks]
        doc_ids, raw_scores = self.bm25.retrieve(q_tok, k=len(self.lex_labels), show_progress=False)
        b_s1 = np.zeros(len(self.s1_profiles), dtype=np.float32)
        b_s2 = 0.0
        for did, sc in zip(doc_ids[0], raw_scores[0]):
            lbl = int(self.lex_labels[did])
            if lbl == self.s2_cls_idx:
                if sc > b_s2:
                    b_s2 = float(sc)
            else:
                if sc > b_s1[lbl]:
                    b_s1[lbl] = float(sc)
        b_max = max(float(b_s1.max()) if len(b_s1) else 0.0, b_s2, 1e-6)
        b_s1_norm = b_s1 / b_max
        b_s2_norm = b_s2 / b_max

        # 3. Dense PicoIntent-JA-90 lane (S1 Mean prototypes vs S2 MaxP bank)
        vec = self._encode_query(text) if q_vec is None else q_vec
        d_s1 = self.C_mean @ vec
        d_s2 = float((self.s2_vecs @ vec).max()) if len(self.s2_vecs) > 0 else 0.0

        # 4. Hybrid fusion & Asymmetric Safety Gate
        comb_s1 = self.wb * b_s1_norm + (1.0 - self.wb) * d_s1
        comb_s2 = self.wb * b_s2_norm + (1.0 - self.wb) * d_s2

        best_idx = int(np.argmax(comb_s1))
        score_s1 = float(comb_s1[best_idx])
        best_profile = self.profile_ids[best_idx]
        margin = score_s1 - float(comb_s2)

        if score_s1 < self.tau_abs:
            return RouteDecision(
                target="SYSTEM_2",
                reason="low_s1_confidence",
                matched_s1_profile=best_profile,
                score_s1=score_s1,
                score_s2=float(comb_s2),
                margin=margin,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if margin < self.s2_margin:
            return RouteDecision(
                target="SYSTEM_2",
                reason="s2_boundary_suppression",
                matched_s1_profile=best_profile,
                score_s1=score_s1,
                score_s2=float(comb_s2),
                margin=margin,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return RouteDecision(
            target="SYSTEM_1",
            reason="accepted_s1",
            matched_s1_profile=best_profile,
            score_s1=score_s1,
            score_s2=float(comb_s2),
            margin=margin,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
