"""Metrics, confidence intervals, latency percentiles, and real RSS/RAM profiling."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (proportion, lower, upper) using 95% Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return p, lo, hi


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile q in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def read_proc_memory_mb(pid: int | None = None) -> dict[str, float]:
    """Read real VmRSS and VmHWM from /proc/<pid>/status in MiB."""
    if pid is None:
        pid = os.getpid()
    status_path = Path(f"/proc/{pid}/status")
    out = {"rss_mb": 0.0, "hwm_mb": 0.0}
    if not status_path.exists():
        return out
    try:
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_mb"] = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                out["hwm_mb"] = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return out


def summarize_results(records: Iterable[dict]) -> dict:
    """Summarize benchmark records into accuracy, Wilson CI, latency, throughput."""
    recs = list(records)
    n = len(recs)
    passed = sum(1 for r in recs if r.get("passed"))
    p, lo, hi = wilson_ci_95(passed, n)
    lats = [float(r.get("latency_s", 0.0)) for r in recs]
    toks = [int(r.get("completion_tokens", 0)) for r in recs]
    total_s = sum(lats)
    total_toks = sum(toks)
    return {
        "n": n,
        "passed": passed,
        "acc_pct": round(p * 100.0, 1),
        "ci_95_low_pct": round(lo * 100.0, 1),
        "ci_95_high_pct": round(hi * 100.0, 1),
        "ci_half_pct": round(((hi - lo) / 2.0) * 100.0, 1),
        "latency_p50_s": round(percentile(lats, 50), 3),
        "latency_p95_s": round(percentile(lats, 95), 3),
        "latency_mean_s": round(total_s / n, 3) if n else 0.0,
        "total_s": round(total_s, 2),
        "qps": round(n / total_s, 3) if total_s > 0 else 0.0,
        "completion_tokens": total_toks,
        "gen_tok_per_s": round(total_toks / total_s, 2) if total_s > 0 else 0.0,
    }
