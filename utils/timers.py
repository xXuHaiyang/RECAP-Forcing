"""Opt-in wall-clock section timers for profiling inference (``RECAP_TIMERS=1``).

``with timers.section("name"):`` accumulates the section's wall time. Enabled, every section
boundary synchronizes CUDA so GPU work is charged to the section that launched it (this removes
CPU/GPU overlap, so totals are an upper bound of the untimed run). Disabled, it is a no-op.
"""

import contextlib
import os
import time
from collections import defaultdict

import torch

ENABLED = os.environ.get("RECAP_TIMERS", "0") == "1"
_totals: dict[str, float] = defaultdict(float)
_counts: dict[str, int] = defaultdict(int)


@contextlib.contextmanager
def section(name: str):
    if not ENABLED:
        yield
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _totals[name] += time.perf_counter() - t0
        _counts[name] += 1


def reset():
    _totals.clear()
    _counts.clear()


def snapshot() -> dict[str, dict[str, float]]:
    return {k: {"seconds": round(v, 3), "count": _counts[k]} for k, v in sorted(_totals.items())}
