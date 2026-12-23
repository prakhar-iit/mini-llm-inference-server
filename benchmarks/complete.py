"""Did the run record everything it promised? Exits 1 and names each missing file, engine or empty column.

Every study must leave each request's (or repeat's) own timings, GPU memory by phase, and what compute and bandwidth
shares are calculated from; every engine must also have them at each text length.

    python benchmarks/complete.py --tag smoke-Llama-3.2-3B --run results/smoke_a/Llama-3.2-3B --lengths 128,512,1024,1984
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from gpu_use import log as gpu_log

RESULTS = Path(__file__).resolve().parent.parent / "results"
ENGINES = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m6fi"]
REQUEST = ["request", "queue_s", "prefill_s", "decode_s", "ttft_s", "tpot_ms", "total_s", "prompt_tokens", "cached_tokens", "output_tokens"]
REPEAT = ["group", "phase", "ms"]
MEMORY = ["weights_gb", "kv_gb", "other_gb", "peak_gb"]
STEP = ["ms", "requests", "text_tokens", "kv_gb", "peak_gb"]
FILES = [("s0", "_reps", REPEAT), ("s0", "_memory", MEMORY), ("s1", "_reps", REPEAT), ("s1", "_memory", MEMORY), ("s2", "_requests", REQUEST),
         ("s3", "_reps", REPEAT), ("s3", "_memory", MEMORY), ("s3", "_mixed_requests", REQUEST), ("s3", "_mixed_steps", STEP),
         ("s4", "-m3_requests", REQUEST), ("s4", "-m4_requests", REQUEST), ("s5", "_memory_requests", REQUEST),
         ("s5", "_pressure_requests", REQUEST), ("s5", "_gpu_memory", MEMORY), ("s5", "_steps", STEP), ("s6", "_fraction_reps", REPEAT),
         ("s6", "_agent", ["ttft_ms", "decode_ms", "prompt_tokens", "cached_tokens"]), ("s6", "_memory", MEMORY), ("s6", "_steps", STEP)]
LADDER = [("_requests", REQUEST), ("_memory", MEMORY), ("_steps", STEP)]
STEP_LOGS = ["s2_steps.jsonl", "s4_m3_steps.jsonl", "s4_m4_steps.jsonl"]  # the server studies' engines write these


def problems(path: Path, columns: list[str], engines: list[str] = []) -> list[str]:
    if not path.exists():
        return [f"{path.name}: missing"]
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return [f"{path.name}: empty"]
    # A request with one output token has no time per token; nothing else may be blank.
    out = [f"{path.name}: no {c}" for c in columns if (any if c == "tpot_ms" else all)(r.get(c) not in ("", None) for r in rows) is False]
    return out + [f"{path.name}: no rows for {e}" for e in engines if e not in {r["group"] for r in rows}]


def main() -> None:
    p = argparse.ArgumentParser(description="Check that a run recorded everything")
    p.add_argument("--tag", required=True)
    p.add_argument("--run", type=Path, help="the folder with smoke_a.sh's logs; checks GPU logs and the servers' step logs")
    p.add_argument("--lengths", default="")
    p.add_argument("--only", help="comma-separated studies to check, such as s3,s5,ladder")
    p.add_argument("--results", type=Path, default=RESULTS)
    args = p.parse_args()
    only = args.only.split(",") if args.only else None
    bad = [x for s, suffix, cols in FILES if not only or s in only for x in problems(args.results / f"{s}_{args.tag}{suffix}.csv", cols)]
    if not only or "ladder" in only:
        for t in [args.tag, *(f"{args.tag}-len{n}" for n in args.lengths.split(",") if n)]:
            bad += [x for suffix, cols in LADDER for x in problems(args.results / f"ladder_{t}{suffix}.csv", cols, ENGINES)]
    if args.run:
        for name in STEP_LOGS:
            path = args.run / name
            lines = path.read_text().splitlines() if path.exists() else []
            if not lines or "kv_tokens_used" not in json.loads(lines[0]):
                bad.append(f"{name}: missing or empty")
        for ok in sorted(args.run.glob("s[0-6]*.ok")) + sorted(args.run.glob("ladder*.ok")):
            log = ok.with_suffix(".gpu.csv")
            if not log.exists() or not log.stat().st_size:
                bad.append(f"{log.name}: no once-per-second GPU log")
            elif "clock_mean" not in (gpu_log(log) or {}):
                bad.append(f"{log.name}: no GPU clock, temperature and slowdown reasons")
        if not (args.run / "dcgm.ok").exists():
            print("note: this GPU gave no DCGM hardware counters, so compute and bandwidth shares are calculated only")
    print("\n".join(["NOT COMPLETE", *(f"  {b}" for b in bad)]) if bad else "complete: every promised measurement is there")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
