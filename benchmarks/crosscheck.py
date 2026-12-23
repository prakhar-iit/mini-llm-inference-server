"""Do the studies agree with each other? Compares numbers that two tests measured separately but should share.

Reads saved results only (no GPU, no torch). Prints every check, writes crosscheck_<tag>.csv, and exits 1 if any two
numbers differ by more than --tolerance, so a run can't be reported without someone looking at the difference.

    python benchmarks/crosscheck.py --results results/session_a --tag smoke-Llama-3.2-3B
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from gpu_use import read
from names import SHORT


def line(points: dict[float, float]):
    """Straight lines between measured points."""
    xs = sorted(points)

    def at(x: float) -> float:
        lo = max([a for a in xs[:-1] if a <= x], default=xs[0])
        hi = xs[xs.index(lo) + 1]
        return points[lo] + (x - lo) / (hi - lo) * (points[hi] - points[lo])

    return at


def checks(res: Path, tag: str, tolerance: float = 0.05) -> list[dict]:
    f = lambda s, x="": res / f"{s}_{tag}{x}.csv"  # noqa: E731
    out = []

    def add(what, a_name, a, b_name, b, unit, at_least=False):
        gap = a / b - 1
        out.append({"check": what, "first": a_name, "first_value": a, "second": b_name, "second_value": b, "unit": unit,
                    "gap": gap, "agree": "yes" if (gap >= 0 if at_least else abs(gap) <= tolerance) else "NO"})

    s0 = line({r["x"]: r["seconds"] * 1e3 for r in read(f("s0")) if r["kind"] == "step_time"})
    pre = [r for r in read(f("s1")) if r["sweep"] == "prefill"]
    ttft, itl = line({r["tokens"]: r["ttft_ms"] for r in pre}), line({r["tokens"]: r["itl_ms"] for r in pre})
    lad = {r["engine"]: r for r in read(f("ladder"))}
    reqs = json.loads((res / f"ladder_{tag}_workload.json").read_text())
    n = len(reqs)
    lens = [(len(r["prompt"]), r["output"]) for r in reqs]
    mean = statistics.fmean
    add("Naive engine: time per token at the same text length", "100-request test", lad["m0"]["tpot_mean_ms"], "Naive study",
        mean(mean(s0(p + i) for i in range(1, o)) for p, o in lens), "ms")
    add("Naive engine: time to read a prompt", "100-request test", lad["m0"]["prefill_s"] / n * 1e3, "Naive study", mean(s0(p) for p, _ in lens), "ms")
    add("KV Cache engine: time per token at the same text length", "100-request test", lad["m1"]["tpot_mean_ms"], "KV Cache study",
        mean(mean(itl(p + i) for i in range(1, o)) for p, o in lens), "ms")
    add("KV Cache engine: time to read a prompt", "100-request test", lad["m1"]["prefill_s"] / n * 1e3, "KV Cache study", mean(ttft(p) for p, _ in lens), "ms")
    add("One request at a time: API Server against KV Cache", "API Server throughput", lad["m2"]["tok_s"], "KV Cache throughput", lad["m1"]["tok_s"], "tokens/s")
    for e, r in lad.items():
        add(f"{SHORT[e]}: prefill + decode fill the run", "prefill + decode", r["prefill_s"] + r["decode_s"], "run time", r["wall_s"], "s")

    q = {r["key"]: r["value"] for r in read(f("s2")) if r["part"] == "queueing"}
    load = min(k.split(":")[0] for k in q)
    add("Prefill of a 128-token prompt", "API Server study", q[f"{load}:prefill_ms"], "KV Cache study", ttft(128), "ms")
    add("One decode step at 128 tokens", "API Server study", q[f"{load}:decode_ms"] / 7, "KV Cache study", itl(128), "ms")
    one = read(f("s3"))[0]
    add("One decode step, one request", "Static Batching study", one["step_ms"], "KV Cache study", itl(128), "ms")

    mem, pr = read(f("s5", "_memory")), read(f("s5", "_pressure"))
    add("Paged engine, the same test run twice", "first run", mem[1]["output_tok_s"], "second run", pr[0]["output_tok_s"], "tokens/s")
    for name, r in [("full memory", mem[1])] + [(f"{r['fraction'] * 100:.3g}% memory", r) for r in pr[1:]]:
        if r["preemptions"]:  # a restarted request must read its whole prompt and at least one output token again
            add(f"PagedKV Cache, {name}: restarted requests read everything again", "tokens read again", r["recomputed_tokens"],
                "least possible", r["preemptions"] * 101, "tokens", at_least=True)
    none = read(f("s6", "_fraction"))[0]
    add("Prefix cache with nothing shared", "cache on", none["ttft_on_ms"], "cache off", none["ttft_off_ms"], "ms")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Compare numbers that two studies should share")
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    p.add_argument("--tag", required=True)
    p.add_argument("--tolerance", type=float, default=0.05)
    args = p.parse_args()
    rows = checks(args.results, args.tag, args.tolerance)
    for r in rows:
        print(f"{r['agree']:<4}{r['check']:<60}{r['first']:<20}{r['first_value']:10.2f}  {r['second']:<16}{r['second_value']:10.2f} "
              f"{r['unit']:<9}{r['gap']:+7.1%}")
    with open(args.results / f"crosscheck_{args.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = sum(r["agree"] == "NO" for r in rows)
    print(f"{len(rows) - bad} of {len(rows)} agree")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
