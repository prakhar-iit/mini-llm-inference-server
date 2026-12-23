"""Every request's own timings, one CSV row each, so the report can show distributions and not only averages.

queue = queued -> scheduled, prefill = scheduled -> first token, decode = first token -> finished (decision 6's
timeline). Requests prefilled in one step all get that step's time: it is how long each of them waited for it.
"""

from __future__ import annotations

import csv
from pathlib import Path


def row(group: str, queued: int, scheduled: int, first: int, finished: int, tokens: int, **extra) -> dict:
    """One request, from its timeline in nanoseconds."""
    return {"group": group, "queue_s": (scheduled - queued) / 1e9, "prefill_s": (first - scheduled) / 1e9,
            "decode_s": (finished - first) / 1e9, "ttft_s": (first - queued) / 1e9,
            "tpot_ms": (finished - first) / 1e6 / (tokens - 1) if tokens > 1 else None,
            "total_s": (finished - queued) / 1e9, "output_tokens": tokens, **extra}


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
