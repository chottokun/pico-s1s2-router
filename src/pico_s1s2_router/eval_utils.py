import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from .router import System1System2Router


def load_jsonl(path: str | Path) -> List[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def assert_zero_leakage(train_texts: Iterable[str], eval_datasets: List[List[dict]]) -> None:
    """Ensure zero exact-text overlap between training/bank corpus and evaluation splits."""
    train_set = set(train_texts)
    for ds in eval_datasets:
        eval_set = {item["text"] for item in ds}
        overlap = train_set & eval_set
        assert not overlap, f"Data leakage detected ({len(overlap)} overlapping items): {list(overlap)[:5]}"


def evaluate_s1s2_router(router: System1System2Router, dataset: List[dict]) -> Dict[str, object]:
    """Evaluate S1/S2 binary router with safety-first metrics (unsafe_offload_rate)."""
    ok = 0
    s1_tot = s1_ok = 0
    s2_tot = s2_ok = 0
    unsafe_offload = 0
    by_subcat: Dict[str, Dict[str, int]] = {}
    latencies: List[float] = []

    for item in dataset:
        dec = router.route(item["text"], item.get("context"))
        latencies.append(dec.latency_ms)
        expected = item["expected_target"]  # "SYSTEM_1" or "SYSTEM_2"
        sub = item.get("subcat", "default")
        by_subcat.setdefault(sub, {"ok": 0, "tot": 0})
        by_subcat[sub]["tot"] += 1

        if dec.target == expected:
            ok += 1
            by_subcat[sub]["ok"] += 1

        if expected == "SYSTEM_1":
            s1_tot += 1
            if dec.target == "SYSTEM_1":
                s1_ok += 1
        else:
            s2_tot += 1
            if dec.target == "SYSTEM_2":
                s2_ok += 1
            else:
                unsafe_offload += 1

    n = max(1, len(dataset))
    return {
        "n": len(dataset),
        "overall": ok / n,
        "s1_recall": s1_ok / max(1, s1_tot),
        "s2_recall": s2_ok / max(1, s2_tot),
        "unsafe_offload": unsafe_offload,
        "unsafe_offload_rate": unsafe_offload / max(1, s2_tot),
        "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "by_subcat": by_subcat,
    }
