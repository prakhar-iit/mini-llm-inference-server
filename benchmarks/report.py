"""Two interactive HTML reports from a run's result files: a short one for a demo (--out; its words are under "exec" in the text
file) and one with every chart and table (--full).

One section per engine of names.py, in order, then all of them together. Engines go by name: numbering them in the output is an error. Charts and metric tables are computed here from the
CSVs. The words (questions, what worked, what didn't, findings, learnings) come from a JSON file, because they need someone to read the results: {"title", "headline", "intro",
"caveat", "next": [...], "step1" (names.ORDER; never shown): {"setup", "questions", "worked", "didnt", "findings", "learnings"}, ...}.

    python benchmarks/report.py --results results/session_a --tag smoke-Llama-3.2-3B --model Llama-3.2-3B --gpu l4 \
        --text results/session_a/report_text.json --out results/session_a/report.html \
        --full results/session_a/report_full.html
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

from crosscheck import checks
from gpu_use import GPUS, SHAPES, Cost, counters, engine_counters, log, phases, request_use, step_use
from names import COMPARISON, ENGINES, MEANS, ORDER, SHORT, axis


def read(path: Path) -> list[dict]:
    def conv(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v or None

    with open(path) as fh:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def g(v: float, unit: str = "") -> str:
    s = f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
    return s + unit


def times(new: float, old: float) -> str:
    return f"{new / old:.1f}×" if new / old >= 1.05 or new / old < 0.95 else "about the same"


def engine_label(engine: str) -> str:
    return axis(engine)


def box(values, m: float = 1.0) -> dict | None:
    """What a box plot draws for one group: percentiles, the average, and every request outside p5 to p95."""
    xs = sorted(v * m for v in values if v is not None)
    if not xs:
        return None
    p = lambda q: xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))]  # noqa: E731
    lo, hi = p(5), p(95)
    return {"n": len(xs), "mean": statistics.fmean(xs), "p5": lo, "p25": p(25), "p50": p(50), "p75": p(75), "p95": hi,
            "p99": p(99), "max": xs[-1], "out": [round(x, 4) for x in xs if x < lo or x > hi]}


BOX = ("Box = the middle half of the requests (p25 to p75); line = median; diamond = average; whiskers = p5 to p95; "
       "dots = single requests outside that. ")


def boxes(label, x, groups: dict, key, unit, m=1.0, color=0, note="", log=False, unit_of="requests") -> dict:
    """One box per group of per-request rows. A log axis is used when `log` and the groups are far apart."""
    stats = [box((r[key] for r in rows), m) for rows in groups.values()]
    mid = [s["p50"] for s in stats if s and s["p50"] > 0]
    log = log and max(mid) > 30 * min(mid)
    ns = sorted({s["n"] for s in stats if s})
    n = f"{ns[0]:,}" if len(ns) == 1 else f"{ns[0]:,} to {ns[-1]:,}"
    return view(label, x, list(groups), [(label.lower(), stats)], unit, "box", colors=[color], log=log,
                note=note + BOX + f"Each box holds {n} {unit_of}." + (" Log scale: each gridline is 10 times the one below." if log else ""))


def pcts(label, x, groups: dict, key, unit, m=1.0, log=False, **kw) -> dict:
    """Median, p95 and p99 side by side, from the same rows as the boxes."""
    stats = [box((r[key] for r in rows), m) for rows in groups.values()]
    n = min(s["n"] for s in stats if s)
    log = log and max(s["p99"] for s in stats if s) > 100 * min(s["p50"] for s in stats if s and s["p50"] > 0)
    return view(label, x, list(groups), [(n_, [s and s[k] for s in stats]) for n_, k in (("median (p50)", "p50"), ("p95", "p95"), ("p99", "p99"))],
                unit, log=log, colors=[3, 4, 5], note=f"95% (p95) or 99% (p99) of requests were at least this fast. With {n} requests, only "
                + ("one is" if n < 200 else f"{n // 100} are") + " slower than p99, so it varies a lot from run to run." + (" Log scale: each gridline is 10 times the one below." if log else ""), **kw)


def repeats(path: Path, x: str, title: str, caption: str, names, phases: dict) -> list[dict]:
    """Box plots of repeated timings ({group, phase, ms} rows); nothing if the run did not save them."""
    rows = read(path) if path.exists() else []
    if not rows:
        return []
    groups = list(dict.fromkeys(r["group"] for r in rows))
    pick = lambda ph: {names(k): [r for r in rows if r["group"] == k and r["phase"] == ph] for k in groups}  # noqa: E731
    return [{"title": title, "caption": caption, "views": [boxes(n, x, pick(ph), "ms", "ms", color=c, unit_of="timings") for ph, (n, c) in phases.items()]}]


def by_length(path: Path, x: str, use, names: dict, caption: str) -> list[dict]:
    """TTFT, time per token, MFU and MBU against text length, one box per length, from every repeated timing.
    `use(phase, tokens, seconds)` gives {compute, bandwidth}."""
    rows = read(path) if path.exists() else []
    if not rows:
        return []
    for r in rows:
        r.update({k: v and v * 100 for k, v in use(r["phase"], r["group"], r["ms"] / 1e3).items()})
    lens = list(dict.fromkeys(r["group"] for r in rows))
    pick = lambda ph: {f"{n:,.0f}": [r for r in rows if r["group"] == n and r["phase"] == ph] for n in lens}  # noqa: E731
    views = [boxes(name, x, pick(ph), "ms", "ms", color=c, unit_of="timings") for ph, (name, c) in names.items()]
    for key, label, how in (("compute", "MFU", "Compute utilization (MFU)"), ("bandwidth", "MBU", "Memory bandwidth utilization (MBU)")):
        views += [boxes(f"{label}, {'every step' if ph == 'step' else ph}", x, pick(ph), key, "% of the GPU's peak", color=c, note=HOW[how], unit_of="timings")
                  for ph, (_, c) in names.items()]
    return [{"title": "How text length changes speed and GPU use", "caption": caption, "views": views}]


def memory_chart(path: Path, x: str, label, phases: dict, caption: str) -> list[dict]:
    """Peak GPU memory per group, one view per phase: weights, KV cache, everything else."""
    rows = read(path) if path.exists() else []
    if not rows:
        return []
    views = []
    for ph, name in phases.items():
        mine = [r for r in rows if r["phase"] == ph]
        views.append(view(f"Memory in {name}", x, [label(r["group"]) for r in mine], [("model weights", [r["weights_gb"] for r in mine]),
                          ("KV cache holding text", [r["kv_gb"] for r in mine]), ("working space and unused KV", [r["other_gb"] for r in mine])], "GB", "stack"))
        views.append(view(f"KV cache in {name}", x, [label(r["group"]) for r in mine], [("KV cache holding text", [r["kv_gb"] * 1e3 for r in mine])], "MB", colors=[1]))
    return [{"title": "GPU memory by phase", "views": [v for v in views if any(any(s["values"]) for s in v["series"])],
             "caption": caption + " Largest amount at any moment of the phase, as counted by PyTorch. Unused KV is memory an engine reserved but has not filled."}]


def engine_by_length(res: Path, tag: str, c: Cost, engine: str) -> list[dict]:
    """One engine at each text length (`ladder.py --prompt-len`): every request's times, every step's GPU use, memory by phase."""
    runs = {}
    for path in res.glob(f"ladder_{tag}-len*_steps.csv"):
        stem = path.name.removesuffix("_steps.csv")
        pick = lambda kind: [r for r in read(res / f"{stem}_{kind}.csv") if r["group"] == engine]  # noqa: B023,E731
        runs[int(stem.rsplit("-len", 1)[1])] = {k: pick(k) for k in ("steps", "requests", "memory")}
    runs = {f"{n:,}": runs[n] for n in sorted(runs) if runs[n]["steps"]}
    if not runs:
        return []
    x = "prompt length (tokens)"
    each = {n: r["requests"] for n, r in runs.items()}
    use = {n: step_use(c, r["steps"], cached=engine != "m0") for n, r in runs.items()}
    phase = lambda ph: {n: [s for s in rows if s["phase"] == ph] for n, rows in use.items()}  # noqa: E731
    both = (("prefill", 0), ("decode", 1))
    views = [boxes(f"{ph.capitalize()} per request", x, each, f"{ph}_s", "s", color=i, note=(P1, D1)[i]) for ph, i in both]
    views += [boxes("TTFT", x, each, "ttft_s", "s"), boxes("TPOT", x, each, "tpot_ms", "ms", color=1)]
    for key, name in (("compute", "MFU"), ("bandwidth", "MBU")):
        views += [boxes(f"{name}, {ph}", x, phase(ph), key, "% of the GPU's peak", color=i, note="Calculated for every engine step. ",
                        unit_of="steps") for ph, i in both]
    for key, name in (("kv_gb", "KV cache holding text"), ("peak_gb", "Peak GPU memory")):
        held = {(n, m["phase"]): m[key] for n, r in runs.items() for m in r["memory"]}
        if any(held.values()):
            views.append(view(name, x, list(runs), [(ph, [held.get((n, ph)) for n in runs]) for ph, _ in both], "GB", colors=[0, 1]))
    count = len(next(iter(each.values())))
    return [{"title": "Time, compute and memory at each text length", "views": views,
             "caption": f"{count} requests sent at once at each length; half of every prompt is shared text."}]


def lengths_overview(res: Path, tag: str, c: Cost, engines: list[str], last: str) -> list[dict]:
    """The text-length runs for the short report: speed of some engines, then GPU use and memory of the last one, by phase."""
    runs = {}
    for path in res.glob(f"ladder_{tag}-len*_steps.csv"):
        stem = path.name.removesuffix("_steps.csv")
        runs[int(stem.rsplit("-len", 1)[1])] = {"speed": {r["engine"]: r["tok_s"] for r in read(res / f"{stem}.csv")},
                                                "memory": {r["phase"]: r for r in read(res / f"{stem}_memory.csv") if r["group"] == last},
                                                "steps": step_use(c, [r for r in read(path) if r["group"] == last])}
    if not runs:
        return []
    ns, x = sorted(runs), "prompt length (tokens)"
    labels = [f"{n:,}" for n in ns]

    def used(n, ph, key):  # share over the whole phase: each step counts for as long as it took
        rows = [r for r in runs[n]["steps"] if r["phase"] == ph]
        return sum(r[key] * r["ms"] for r in rows) / sum(r["ms"] for r in rows)

    both = (("reading prompts (prefill)", "prefill"), ("generating (decode)", "decode"))
    return [{"title": "Speed", "views": [view("Output throughput", x, labels, [(SHORT[e], [runs[n]["speed"][e] for n in ns]) for e in engines], "tokens/s", log=True, colors=[0, 1, 2, 5],
                                              note="Log scale: each gridline is 10 times the one below.")]},
            {"title": "Compute", "views": [view(name, x, labels, [(s, [used(n, ph, key) for n in ns]) for s, ph in both], "% of the GPU's peak", colors=[0, 1])
                                           for name, key in (("Compute (MFU)", "compute"), ("Memory speed (MBU)", "bandwidth"))]},
            {"title": "Memory", "views": [view(name, x, labels, [(s, [runs[n]["memory"][ph][key] for n in ns]) for s, ph in both], "GB", colors=[0, 1])
                                          for name, key in (("KV cache", "kv_gb"), ("Peak GPU memory", "peak_gb"))]}]


PHASES = (("reading prompts (prefill)", "prefill"), ("generating (decode)", "decode"))
CALCULATED = "Compute and memory speed are calculated from the model's size and measured times."


def use_views(x: str, labels: list[str], get) -> list[dict]:
    """The short report's four views of GPU use, by phase; `get(i, phase, key)` gives a value or None. Views with no data are left out."""
    out = []
    for name, key, unit in (("Compute (MFU)", "compute", "% of the GPU's peak"), ("Memory speed (MBU)", "bandwidth", "% of the GPU's peak"),
                            ("KV cache size", "kv_gb", "GB"), ("Peak GPU memory", "peak_gb", "GB")):
        series = [(s, [get(i, ph, key) for i in range(len(labels))]) for s, ph in PHASES]
        if any(v for _, vs in series for v in vs):
            out.append(view(name, x, labels, series, unit, colors=[0, 1]))
    return out


def use_title(get, i: int) -> str:
    n = lambda ph, key: f"{v:.0f}%" if (v := get(i, ph, key)) >= 1 else "under 1%"  # noqa: E731
    return (f"Reading uses {n('prefill', 'compute')} of the compute and {n('prefill', 'bandwidth')} of the memory speed; "
            f"writing uses {n('decode', 'compute')} and {n('decode', 'bandwidth')}")


def engine_use(res: Path, tag: str, c: Cost, engine: str) -> dict | None:
    """One engine's compute, memory speed, KV cache and peak memory in each phase at each text length, for the short report."""
    runs = {}
    for path in res.glob(f"ladder_{tag}-len*_steps.csv"):
        stem = path.name.removesuffix("_steps.csv")
        steps = step_use(c, [r for r in read(path) if r["group"] == engine], cached=engine != "m0")
        if not steps:
            continue
        got = runs[int(stem.rsplit("-len", 1)[1])] = {(r["phase"], k): r[k] for r in read(res / f"{stem}_memory.csv") if r["group"] == engine for k in ("kv_gb", "peak_gb")}
        for ph in ("prefill", "decode"):  # over the whole phase: each step counts for as long as it took
            mine = [r for r in steps if r["phase"] == ph]
            got.update({(ph, k): sum(r[k] * r["ms"] for r in mine) / sum(r["ms"] for r in mine) for k in ("compute", "bandwidth") if mine})
    if not runs:
        return None
    ns = sorted(runs)
    get = lambda i, ph, key: runs[ns[i]].get((ph, key))  # noqa: E731
    at = min(range(len(ns)), key=lambda i: abs(ns[i] - 1024))
    return {"key": "gpu", "title": use_title(get, at), "views": use_views("prompt length (tokens)", [f"{n:,}" for n in ns], get),
            "caption": f"16 requests sent at once at each length. The title is for {ns[at]:,} tokens. {CALCULATED}"
                       + (" Page copies are not counted, so the real memory speed is higher." if engine in ("m5", "m6") else "")}


STATS = (("average (number shown)", "mean"), ("median (p50)", "p50"), ("p95", "p95"), ("p99", "p99"))


def over_time(rows: list[dict], key: str) -> dict | None:
    """STATS of a per-step value, each step counting for as long as it took: p95 = at or below this for 95% of the phase's time."""
    xs = sorted((r[key], r["ms"]) for r in rows if r.get(key) is not None)
    if not xs:
        return None
    total = sum(ms for _, ms in xs)

    def p(q):
        done = 0.0
        for v, ms in xs:
            done += ms
            if done >= q / 100 * total:
                return v
        return xs[-1][0]

    return {"mean": sum(v * ms for v, ms in xs) / total, "p50": p(50), "p95": p(95), "p99": p(99)}


def comparison(res: Path, tag: str, c: Cost, engines: list[str]) -> dict:
    """The summary's two groups of charts, every engine side by side: each request's times, then GPU use and memory in each phase."""
    names = [engine_label(e) for e in engines]
    reqs, steps = (read(res / f"ladder_{tag}_{kind}.csv") for kind in ("requests", "steps"))
    use = {e: step_use(c, [r for r in steps if r["group"] == e], cached=e != "m0") for e in engines}

    def panel(label, unit, stats, log=False):
        return view(label, "engine", names, [(n, [s and s[k] for s in stats]) for n, k in STATS], unit, colors=[0, 3, 4, 5], log=log, tops=True)

    times_ = [panel(label, unit, [box(r[key] for r in reqs if r["group"] == e) for e in engines], log) for label, key, unit, log in (
        ("Time to first token (TTFT)", "ttft_s", "s", True), ("Time per output token (TPOT)", "tpot_ms", "ms", False),
        ("Prefill time per request", "prefill_s", "s", False), ("Decode time per request", "decode_s", "s", False))]
    phase = lambda ph, key: [over_time([r for r in use[e] if r["phase"] == ph], key) for e in engines]  # noqa: E731
    gpu = [panel(f"{name}, {ph}", "% of the GPU's peak", phase(ph, key)) for name, key in (("Compute (MFU)", "compute"), ("Memory speed (MBU)", "bandwidth"))
           for ph in ("prefill", "decode")]
    kv = [s if s and s["p99"] else None for s in (over_time(use[e], "kv_gb") for e in engines)]
    gpu += [panel("KV cache holding text", "GB", kv),
            view("Peak GPU memory", "engine", names, [("largest", [max((r["peak_gb"] for r in use[e] if r["peak_gb"] is not None), default=None) for e in engines])], "GB", colors=[2])]
    last, first = (phase("decode", "bandwidth")[i]["mean"] for i in (-1, 0))
    n = min(sum(r["group"] == e for r in reqs) for e in engines)
    return {"spread": {"title": "How long requests take on each engine", "panels": times_,
                       "caption": f"The same {n} requests on every engine. The number above each group is the average. p95 and p99: 95% or 99% of requests were at least this fast"
                       + (", so p99 is the second-slowest request. " if n == 100 else ". ") + "Prefill and decode are the time spent on one request's own steps, which it may share with others."},
            "use": {"title": f"The final engine uses {last:.0f}% of the GPU's memory speed while writing; the naive one uses {first:.0f}%", "panels": gpu,
                    "caption": f"The same run, measured at every engine step. The number above each group is the average over time; p95: at or below this for 95% of the time. {CALCULATED} "
                    f"The page copies in {SHORT['m5']} and {SHORT['m6']} are not counted, so their real memory speed is higher. The naive engine has no KV cache. Peak GPU memory is one value per engine."}}


def lead_with_comparison(page: dict, groups: dict) -> dict:
    """Put the engines' side-by-side comparison first and fold each engine's own charts away. Figures 2 and 3 keep their titles' keys, so their notes stay."""
    page["spread"] = {**groups["spread"], **({"title": page["spread"]["title"]} if page.get("spread") else {})}
    page["use"] = groups["use"]
    hero = page["hero"]
    hero["views"] = [v for v in hero["views"] if v["label"] not in ("TTFT", "TPOT")]
    hero["caption"] = "The same 100 requests, sent at once, on every engine. Prefill and decode are totals for the whole run."
    for s in page["studies"]:
        s["fold"] = s["id"] != slug(COMPARISON[2])
        for ch in s["charts"]:
            timed = [n for n in ("TTFT", "TPOT") if n in {v["label"] for v in ch["views"]}]
            if timed and "average" not in ch["caption"]:
                ch["caption"] += f" {' and '.join(timed)} {'are averages' if timed[1:] else 'is the average'} over the requests."
            for v in ch["views"]:  # the same averages as the summary, not a second estimate
                if v["label"] == "MBU" and v["x"] == "engine":
                    for one, ph in zip(v["series"], ("prefill", "decode"), strict=True):
                        panel = next(p for p in groups["use"]["panels"] if p["label"] == f"Memory speed (MBU), {ph}")
                        one["values"] = panel["series"][0]["values"][:len(one["values"])]
    return page


def mixed_use(uses: list[dict], run: Path, c: Cost) -> dict | None:
    """Static against continuous batching on the mixed traffic, from the two servers' step logs."""
    names = {"Static batching": "m3", "Continuous batching": "m4"}
    got = {(r["case"], r["phase"], k): r[k] and r[k] * 100 for r in uses if r["study"] == "S4" for k in ("compute", "bandwidth")}
    for name, e in names.items():
        path = run / f"s4_{e}_steps.jsonl"
        if not path.exists():
            return None
        for s in map(json.loads, path.read_text().splitlines()):
            k = (name, "prefill" if s["prefill_tokens"] else "decode", "kv_gb")
            got[k] = max(got.get(k, 0), s["kv_tokens_used"] * c.kv_bytes / 1e9)
    cases = list(names)
    get = lambda i, ph, key: got.get((cases[i], ph, key))  # noqa: E731
    a, b = get(0, "decode", "compute"), get(1, "decode", "compute")
    return {"key": "gpu", "title": f"While writing, continuous batching uses {b:.1f}% of the compute, static batching {a:.1f}%",
            "views": use_views("engine", [engine_label(e) for e in names.values()], get),
            "caption": f"The same 200 requests. {CALCULATED} The KV cache is its largest size; peak GPU memory was not logged in this test."}


def by_group(path: Path, names: dict) -> dict:
    """A per-request CSV as {display name: rows}, in the order of `names`; empty if the run did not save one."""
    rows = read(path) if path.exists() else []
    found = {n: [r for r in rows if str(r["group"]) == k] for k, n in names.items()}
    return {n: v for n, v in found.items() if v}


Q1 = "Queue = the engine starts the request − the request arrives. "
P1 = "Prefill per request = first token ready − the engine starts the request. Requests read together in one step all wait for that whole step. "
D1 = "Decode per request = last token − first token, including pauses while other prompts are read. "


def view(label, x, labels, series, unit, type="bar", **kw) -> dict:
    unit = {"s": "seconds", "ms": "milliseconds"}.get(unit, unit)
    return {"label": label, "x": x, "labels": [str(v) for v in labels], "unit": unit, "type": type,
            "series": [{"name": n, "values": v} for n, v in series], **kw, "note": HOW.get(label, "") + kw.get("note", "")}


# What each figure shows and which statistic it plots, in figure order per section; the page adds "Figure N."
TPUT = "Output throughput = output tokens generated by all requests ÷ run time. Higher is better. "
TTFT = "Time to first token (TTFT) = first token received − request sent, so it includes waiting in the queue. Lower is better. "
TPOT = "Time per output token (TPOT) = (last token − first token) ÷ (output tokens − 1), per request. Lower is better. "
ITL = "Inter-token latency (ITL) = the gap between one token and the next. Lower is better. "
PRE = "Total prefill time = time the engine spends in steps that read prompts, added up. Queue time is not included. "
DEC = "Total decode time = time the engine spends in steps that generate tokens, added up. "
SPLIT = "Queue = waiting before the engine starts the request; prefill = reading its prompt; decode = from its first token to its last. "
METRICS = [  # name, what it tells you, how it is calculated, better
    ("Output throughput (tokens/s)", "How much the whole server produces. Decides cost per token.", "Output tokens of all requests ÷ run time", "Higher"),
    ("Time to first token (TTFT)", "How long a user waits before the answer starts.", "First token received − request sent. Includes queue and prefill", "Lower"),
    ("Time per output token (TPOT)", "How fast the answer then appears for one user.", "(Last token − first token) ÷ (output tokens − 1), for each request", "Lower"),
    ("Inter-token latency (ITL)", "Whether the answer stutters. TPOT averages pauses away; ITL shows them.", "Time between each token and the next", "Lower"),
    ("Goodput (requests/s)", "Useful speed: only requests that were fast enough count.", "Requests meeting both the TTFT and TPOT targets ÷ run time", "Higher"),
    ("Queue time", "Waiting because the server is busy.", "Engine starts the request − request arrives", "Lower"),
    ("Prefill time per request", "How long one request spends having its prompt read. Limited mainly by the GPU's compute.", "First token ready − engine starts the request", "Lower"),
    ("Decode time per request", "How long one answer takes to generate after its first token. Limited mainly by GPU memory speed.", "Last token − first token", "Lower"),
    ("Total prefill, total decode", "How the GPU split its time over the whole run. Not what one user waits.", "All engine steps that read prompts, added up; all steps that generate tokens, added up", "Lower"),
    ("Compute utilization (MFU)", "Share of the GPU's calculating power doing useful work.", "Calculations the model needs ÷ time ÷ GPU's peak (121 trillion/s on the L4)", "Higher"),
    ("Memory bandwidth utilization (MBU)", "Share of the GPU's memory speed in use.", "Weights and KV read ÷ time ÷ GPU's peak (300 GB/s on the L4)", "Higher"),
    ("Average, median (p50), p99", "Median: half the requests were faster. p99: 99% were faster, so it shows the slowest 1%.", "Over all requests of a run. Each caption says which one is plotted", "–"),
    ("Box plot", "How much requests differ, not only the average. A tall box or long whiskers mean uneven service.", "Box: p25 to p75. Line: median. Diamond: average. Whiskers: p5 to p95. Dots: requests outside that", "Short, low"),
]
CAPTIONS = {
    "M": ["The GPU's view: totals for the whole run, with the same requests sent to every engine at once. These are not what one "
          "user waits; the next figure shows that."],
    "S0": ["Fixed text lengths of random text. Time to generate one token when the whole text is reread every time (median of repeated runs), and the total time to "
           "generate a short answer (one run)."],
    "S1": ["The same fixed text lengths with and without the KV cache, using random text. Times are medians of repeated runs."],
    "S2": ["One request at a time on the web server, as requests arrive faster. The queue, prefill and decode split and the wait "
           "are averages; time to first token shows the median and the slowest 1%."],
    "S3": ["Requests with equal prompts run together in one batch. A decode step gives every request one token; its time is the "
           "median step. Prefill is one measurement per batch size."],
    "S4": ["The same real requests, arriving over time, on both engines. The time split shows averages; the other times show "
           "the slowest 1% of requests or gaps."],
    "S5": ["The same requests with the same amount of KV memory, reserved up front or handed out in pages. Prefill and decode are "
           "totals over the run.",
           "The paged engine as its KV memory shrinks. Paused requests lose their stored text and have to be read again. "
           "Time to first token is for the slowest 1%.",
           "Median time for one decode step with each attention kernel, at the number of requests and text length on the button."],
    "S6": ["Prompts of equal length in which a growing share of the text is the same. Times are averages, without the first "
           "request, which fills the cache.",
           "Agent conversations that resend their history on every turn, with the prefix cache off and on. Totals over all turns."],
}
HOW = {"Output throughput": TPUT, "Time to first token (TTFT)": TTFT, "Time to first token (p99)": TTFT,
       "Time per output token (TPOT)": TPOT, "Time per output token (p99)": TPOT, "Inter-token latency (p99)": ITL,
       "Total prefill time": PRE, "Total decode time": DEC, "Total prefill and decode": PRE + DEC, "Prefill vs decode": PRE + DEC,
       "Where time goes": SPLIT, "Queue, prefill, decode": SPLIT,
       "Compute utilization (MFU)": "MFU = calculations the model needs ÷ time ÷ the GPU's peak calculations per second. ",
       "Memory bandwidth utilization (MBU)": "MBU = bytes of weights and KV read ÷ time ÷ the GPU's peak bytes per second. "}



def gpu_charts(study: str, uses: list[dict], logs: list[tuple[str, dict]]) -> list[dict]:
    """The GPU chart of one study: compute and bandwidth by phase, then the once-per-second log if there is one."""
    mine = [r for r in uses if r["study"] == study]
    cases = list(dict.fromkeys(r["case"] for r in mine))
    views = []
    for key, name in (("compute", "Compute utilization (MFU)"), ("bandwidth", "Memory bandwidth utilization (MBU)")):
        got = {(r["case"], r["phase"]): r[key] for r in mine if r[key] is not None}
        series = [(label, [None if (c, ph) not in got else got[c, ph] * 100 for c in cases])
                  for ph, label in (("prefill", "reading prompts (prefill)"), ("decode", "generating (decode)"))
                  if any((c, ph) in got for c in cases)]
        if series:
            labels = [engine_label(c) if c in ENGINES else c.replace(", ", "\n", 1) for c in cases]
            views.append(view(name, "engine" if study == "M" else "test", labels, series, "% of the GPU's peak",
                              colors=[int(s[0].startswith("generating")) for s in series],
                              note=("Generating (decode) only. " if len(series) == 1 and series[0][0].startswith("gen") else "")
                              + "Share of the GPU's top speed, calculated from the saved timings; estimates where requests overlap. "
                              + ("Prefill bandwidth is a minimum: weights read once per pass, plus the KV written. " if key == "bandwidth" and len(series) > 1 else "")
                              + "A missing bar was not measured."))
    for name, g_ in logs:
        if "dram" in g_:
            views.append(view(f"Hardware counters over time{name}", "seconds since the start", g_["seconds"],
                              [("memory interface active", g_["dram"]), ("compute units active", g_["sm"]), ("matrix units active", g_["tensor"])], "% of the time", "line",
                              note="Counted by the GPU itself (NVIDIA DCGM), once per second, model loading included. "
                                   "Memory interface active is the measured counterpart of MBU; matrix units active, of MFU."))
            continue
        for key, label, unit in (("busy", "GPU busy", "% of the time"), ("power", "Power", "watts"), ("memory", "Memory", "GB"), ("clock", "GPU clock", "MHz"), ("temperature", "Temperature", "°C")):
            if key not in g_:  # runs before 2026-12-23
                continue
            views.append(view(f"{label} over time{name}", "seconds since the start", g_["seconds"], [(label, g_[key])], unit, "line",
                              note=f"Average {g_['busy_mean']:.0f}% busy and {g_['power_mean']:.0f} W; peak memory {g_['memory_peak']:.1f} GB."
                              + (f" While working: {g_['clock_mean']:.0f} MHz on average; held back by the power limit {g_['power_capped']:.0f}% of the time, by heat {g_['too_hot']:.0f}%." if "clock" in g_ else "")))
    where = "every engine" if study == "M" else "this study"
    return [{"title": "How much of the GPU each phase uses", "views": views,
             "caption": f"Share of the GPU's peak compute and memory bandwidth used while reading and generating, for {where}."}] if views else []


def build(res: Path, tag: str, words: dict, model: str, gpu: str) -> dict:
    f = lambda study, suffix="": res / f"{study}_{tag}{suffix}.csv"  # noqa: E731
    col = lambda rows, k, m=1.0: [None if r.get(k) is None else r[k] * m for r in rows]  # noqa: E731
    out = {}

    s0 = read(f("s0"))
    step0 = {int(r["x"]): r["seconds"] * 1e3 for r in s0 if r["kind"] == "step_time"}
    s1 = read(f("s1"))
    pre = [r for r in s1 if r["sweep"] == "prefill"]
    ttft1, itl1 = {int(r["tokens"]): r["ttft_ms"] for r in pre}, {int(r["tokens"]): r["itl_ms"] for r in pre}
    lens = [n for n in step0 if n in itl1]
    top = lens[-1]
    out["S0"] = {"charts": [{"title": "Without a cache, every token costs a full read of the text", "views": [
        view("Time per token", "text length (tokens)", step0, [("every token, first and later", list(step0.values()))], "ms", "line"),
        view("Total time so far", "tokens generated", [int(r["x"]) for r in s0 if r["kind"] == "cumulative"][3::4],
             [("time", [r["seconds"] for r in s0 if r["kind"] == "cumulative"][3::4])], "s", "line")]}],
        "metrics": {"head": ["Text length", "Time to first token", "Each later token", "Speed"],
                    "rows": [[f"{n:,} tokens", g(v, " ms"), g(v, " ms"), g(1e3 / v, " tok/s")] for n, v in step0.items()]}}
    out["S1"] = {"charts": [{"title": "The cache keeps every later token cheap", "views": [
        view("Time per later token (decode)", "text length (tokens)", lens, [("naive", [step0[n] for n in lens]), ("KV cache", [itl1[n] for n in lens])], "ms"),
        view("Time to first token (prefill)", "text length (tokens)", lens, [("naive", [step0[n] for n in lens]), ("KV cache", [ttft1[n] for n in lens])], "ms"),
        view("Compute utilization in prefill", "prompt length (tokens)", [int(r["tokens"]) for r in pre], [("compute used", col(pre, "mfu", 100))], "% of peak")]}],
        "metrics": {"gain": True, "head": ["Text length", "Time to first token (prefill)", "Each later token (decode)", "Decode vs no cache"],
                    "rows": [[f"{n:,} tokens", g(ttft1[n], " ms"), g(itl1[n], " ms"), times(step0[n], itl1[n]) + " faster"] for n in lens]}}

    c = Cost(model, gpu)
    out["S0"]["charts"] += by_length(f("s0", "_reps"), "text length (tokens)", lambda ph, n, s: c.prefill(c.read_flops(n, all_logits=True), s, 1),
                                     {"step": ("Time per token", 0)}, "Every repeated timing at each text length.")
    out["S1"]["charts"] += by_length(f("s1", "_reps"), "prompt length (tokens)",
                                     lambda ph, n, s: c.prefill(c.read_flops(n), s, 1, n) if ph == "prefill" else c.decode(1, 1, n, s),
                                     {"prefill": ("TTFT (prefill)", 0), "decode": ("Time per token (decode)", 1)},
                                     "One request at a time, so TTFT is prefill alone and TPOT is one decode step. Every repeat at each prompt length.")
    tokens = lambda k: f"{k:,.0f}"  # noqa: E731
    out["S0"]["charts"] += memory_chart(f("s0", "_memory"), "text length (tokens)", tokens, {"step": "every step"}, "One request; no KV cache is kept.")
    out["S1"]["charts"] += memory_chart(f("s1", "_memory"), "prompt length (tokens)", tokens, {"prefill": "prefill", "decode": "decode"}, "One request, answer of 16 tokens.")

    raw = read(f("s2"))
    s2: dict = {}
    for r in raw:
        if r["part"] == "queueing":
            rho, k = r["key"].split(":")
            s2.setdefault(rho.split("=")[1], {})[k] = r["value"]
    over = {r["key"]: r["value"] for r in raw if r["part"] == "overhead_ms"}
    rhos, q = [f"{float(k):.0%}" for k in s2], list(s2.values())
    other = over["client_ttft"] - over["prefill"]
    out["S2"] = {"charts": [{"title": "Load adds waiting, not GPU time", "views": [
        view("Queue, prefill, decode", "load (share of capacity)", rhos, [("waiting in the queue", col(q, "queue_ms")), ("reading prompts (prefill)", col(q, "prefill_ms")), ("generating (decode)", col(q, "decode_ms"))], "ms", "stack", colors=[2, 0, 1]),
        view("Wait vs theory", "load (share of capacity)", rhos, [("measured", col(q, "mean_wait_ms")), ("queueing theory (M/D/1)", col(q, "mdl_predicted_wait_ms"))], "ms", "line"),
        view("Time to first token (TTFT)", "load (share of capacity)", rhos, [("median (p50)", col(q, "ttft_p50_ms")), ("p99 (slowest 1%)", col(q, "ttft_p99_ms"))], "ms", "line", ref={"name": "target", "value": 1000})]}],
        "metrics": {"head": ["Load", "Queue", "Prefill", "Decode", "TTFT, median", "TTFT, p99"],
                    "rows": [["Idle server", g(over["queue"], " ms"), g(over["prefill"], " ms"), "1 token only", g(over["client_ttft"], " ms"), "–"]]
                    + [[n, *(g(r[k], " ms") for k in ("queue_ms", "prefill_ms", "decode_ms", "ttft_p50_ms", "ttft_p99_ms"))] for n, r in zip(rhos, q)]}}

    each = by_group(f("s2", "_requests"), {k: n for k, n in zip(s2, rhos)})
    if each:
        out["S2"]["charts"].insert(0, {"title": "How each phase varies from request to request", "caption":
            "Every request at each load level, timed inside the server.", "views": [
                boxes("Queue per request", "load (share of capacity)", each, "queue_s", "ms", 1e3, 2, Q1),
                boxes("Prefill per request", "load (share of capacity)", each, "prefill_s", "ms", 1e3, 0, P1),
                boxes("Decode per request", "load (share of capacity)", each, "decode_s", "ms", 1e3, 1, D1),
                boxes("Time to first token (TTFT)", "load (share of capacity)", each, "ttft_s", "ms", 1e3),
                pcts("TTFT percentiles", "load (share of capacity)", each, "ttft_s", "ms", 1e3),
                pcts("TPOT percentiles", "load (share of capacity)", each, "tpot_ms", "ms")]})

    s3, mixed = read(f("s3")), read(f("s3", "_mixed"))
    b = [int(r["batch"]) for r in s3]
    out["S3"] = {"charts": [{"title": "Batching multiplies speed while each request barely slows", "views": [
        view("Output throughput", "requests at once", b, [("measured", col(s3, "tok_s")), ("perfect scaling", [s3[0]["tok_s"] * x for x in b])], "tokens/s", "line"),
        view("Prefill vs decode", "requests at once", b, [("prefill, whole batch", col(s3, "prefill_ms")), ("decode, one token each", col(s3, "step_ms"))], "ms", "line"),
        view("Cost per request", "requests at once", b, [("prefill per prompt", [r["prefill_ms"] / r["batch"] for r in s3]), ("decode per token", [r["step_ms"] / r["batch"] for r in s3])], "ms", "line", log=True)]}],
        "metrics": {"gain": True, "head": ["Requests at once", "Prefill, whole batch", "Time per token", "Output throughput", "Gain"],
                    "rows": [[x, g(r["prefill_ms"], " ms"), g(r["step_ms"], " ms"), g(r["tok_s"], " tok/s"), times(r["tok_s"], s3[0]["tok_s"])] for x, r in zip(b, s3)]
                    + [["200 mixed requests: median wait", "–", "–", g(statistics.median(r["queue_wait_s"] for r in mixed), " s"), "–"]]}}

    out["S3"]["charts"] += repeats(f("s3", "_reps"), "requests at once", "How steady the timings are", "Every repeated batch prefill and every decode step at each batch size.",
                                   lambda k: f"{k:.0f}", {"prefill": ("Prefill, whole batch", 0), "decode": ("Decode, one step", 1)})
    size = lambda r: next(n for top, n in ((64, "16 to 64"), (256, "65 to 256"), (512, "257 to 512")) if r["output_tokens"] <= top)  # noqa: E731
    lots = {n: [dict(r, run_s=r["queued_to_finished_s"] - r["queue_wait_s"]) for r in mixed if size(r) == n] for n in ("16 to 64", "65 to 256", "257 to 512")}
    out["S3"]["charts"].append({"title": "Static batching: short answers wait as long as long ones", "caption":
        f"{len(mixed)} requests with answers of 16 to 512 tokens, run in fixed batches and grouped by answer length.", "views": [
            boxes("Total time per request", "answer length (tokens)", lots, "queued_to_finished_s", "s", color=2, note="Total = finished − sent. "),
            boxes("Queue per request", "answer length (tokens)", lots, "queue_wait_s", "s", color=2, note=Q1),
            boxes("Time in the batch", "answer length (tokens)", lots, "run_s", "s", color=1, note="Time in the batch = finished − the engine starts the request; prefill and decode together. ")]})

    m3, m4 = read(f("s4", "-m3"))[0], read(f("s4", "-m4"))[0]
    both, names = [m3, m4], ["Static Batching", "Continuous Batching"]
    stages = [("waiting in the queue", "queue_ms"), ("reading the prompt (prefill)", "prefill_ms"), ("generating (decode)", "decode_ms")]
    kinds = ["long prompts", "short prompts"]
    lat = lambda k, m=1.0: [(n, [r[f"a_{k}"] * m, r[f"b_{k}"] * m]) for n, r in zip(names, both)]  # noqa: E731
    rows4 = [("Finished requests per second", "requests_s", "", 1), ("Output throughput", "output_tok_s", " tok/s", 1),
             ("Goodput: requests/s meeting both targets", "goodput_req_s", "", 1), ("TTFT median, short prompts", "b_ttft_p50_ms", " s", 1e-3),
             ("TTFT p99, short prompts", "b_ttft_p99_ms", " s", 1e-3), ("TTFT p99, long prompts", "a_ttft_p99_ms", " s", 1e-3),
             ("TPOT p99, short prompts", "b_tpot_p99_ms", " ms", 1), ("ITL p99, short prompts", "b_itl_p99_ms", " ms", 1),
             *[(f"{s.capitalize()}, short prompts (mean)", f"b_{k}", " s", 1e-3) for s, k in stages]]
    out["S4"] = {"charts": [{"title": "Same 200 requests: static vs continuous batching", "views": [
        view("Where time goes", "average request", [f"{n}\n{k}" for k in kinds for n in names],
             [(s, [r[f"{c}_{k}"] / 1e3 for c in "ab" for r in both]) for s, k in stages], "s", "stack", colors=[2, 0, 1]),
        view("Time to first token (p99)", "request type", kinds, lat("ttft_p99_ms", 1e-3), "s"),
        view("Time per output token (p99)", "request type", kinds, lat("tpot_p99_ms"), "ms", ref={"name": "target", "value": 50}),
        view("Output throughput", "engine", names, [("output throughput", col(both, "output_tok_s"))], "tokens/s"),
        view("Inter-token latency (p99)", "engine, short prompts", names, [("inter-token latency", col(both, "b_itl_p99_ms"))], "ms")]}],
        "metrics": {"gain": True, "head": ["Metric", "Static Batching", "Continuous Batching", "Continuous ÷ static"],
                    "rows": [[n, g(m3[k] * m, u), g(m4[k] * m, u), f"{m4[k] / m3[k]:.2f}×"] for n, k, u, m in rows4]}}

    each = {}
    for c, kind in zip("ab", kinds):
        for n, e in zip(names, ("-m3", "-m4")):
            got = by_group(f("s4", e + "_requests"), {c: f"{n}\n{kind}"})
            each.update({k: [r for r in v if r["rate"] == v[0]["rate"]] for k, v in got.items()})
    if each:
        out["S4"]["charts"].insert(0, {"title": "How each phase varies from request to request", "caption": "Every request on both engines at the first arrival rate.", "views": [
            boxes("Prefill per request", "engine and request type", each, "prefill_s", "s", note=P1),
            boxes("Decode per request", "engine and request type", each, "decode_s", "s", color=1, note=D1),
            boxes("Queue per request", "engine and request type", each, "queue_s", "s", color=2, note=Q1),
            boxes("Time to first token (TTFT)", "engine and request type", each, "client_ttft_s", "s"),
            boxes("Time per output token (TPOT)", "engine and request type", each, "client_tpot_ms", "ms", color=1),
            pcts("TTFT percentiles", "engine and request type", each, "client_ttft_s", "s"),
            pcts("TPOT percentiles", "engine and request type", each, "client_tpot_ms", "ms", ref={"name": "target", "value": 50})]})

    mem, pr, ker = read(f("s5", "_memory")), read(f("s5", "_pressure")), read(f("s5", "_kernels"))
    fa = f("s5", "-fa_kernels")
    ker += [r for r in read(fa) if r["backend"] == "flash_attn"] if fa.exists() else []
    # Runs before engine_check.py measured both layouts on the newest engine, prefix cache on (words["checks"] says so).
    real_m4 = mem[0]["mode"] == "contiguous"
    layouts = ["Reserved (Continuous Batching)", "Paged (PagedKV Cache)"] if real_m4 else ["Reserved (imitated)", "Paged (Prefix Cache code)"]
    shapes = list(dict.fromkeys((int(r["batch"]), int(r["context"])) for r in ker))
    nice = {"contiguous": "reserved slots\n(not paged)", "torch_ref": "our simple kernel\n(PagedKV, Prefix Cache)", "flashinfer": "FlashInfer\n(Flash Attention)", "flash_attn": "flash-attn\n(tested, not used)"}
    kv = {(r["backend"], int(r["batch"]), int(r["context"])): r["step_ms"] for r in ker}
    pool = [f"{r['fraction'] * 100:.3g}%" for r in pr]
    kernel_views = [view(f"{x} request{'s' if x > 1 else ''}, {c:,} tokens each", "attention kernel", [n for k, n in nice.items() if (k, x, c) in kv],
                         [("time per token", [kv[k, x, c] for k in nice if (k, x, c) in kv])], "ms") for x, c in shapes]
    out["S5"] = {"charts": [
        {"title": "Same KV memory: reserved vs paged", "views": [
            view("Output throughput", "memory layout", layouts, [("output throughput", col(mem, "output_tok_s"))], "tokens/s"),
            view("Requests at once", "memory layout", layouts, [("average running", col(mem, "mean_running"))], "requests"),
            view("Prefill vs decode", "memory layout", layouts, [("reading prompts (prefill)", col(mem, "prefill_s")), ("generating (decode)", col(mem, "decode_s"))], "s", "stack")]},
        {"title": "Shrinking the KV memory", "views": [
            view("Output throughput", "KV memory (share of 1 GB)", pool, [("output throughput", col(pr, "output_tok_s"))], "tokens/s", "line"),
            view("Prefill vs decode", "KV memory (share of 1 GB)", pool, [("prefill, redone work included", col(pr, "prefill_s")), ("generating (decode)", col(pr, "decode_s"))], "s", "stack"),
            view("Preemptions", "KV memory (share of 1 GB)", pool, [("preemptions", col(pr, "preemptions"))], "requests paused and restarted"),
            view("Time to first token (p99)", "KV memory (share of 1 GB)", pool, [("time to first token", col(pr, "ttft_p99_s"))], "s", "line")]},
        {"title": "One decode step by attention kernel", "views": kernel_views[::-1]}],
        "metrics": {"gain": True, "head": ["Metric", *layouts, "Paged ÷ reserved"],
                    "rows": [[n, g(mem[0][k], u), g(mem[1][k], u), f"{mem[1][k] / mem[0][k]:.2f}×" if mem[0][k] else "–"] for n, k, u in
                             (("Output throughput", "output_tok_s", " tok/s"), ("Requests running, average", "mean_running", ""), ("TTFT, median", "ttft_p50_s", " s"),
                              ("TTFT, p99", "ttft_p99_s", " s"), ("ITL, median", "itl_p50_ms", " ms"), ("Prefill, total", "prefill_s", " s"),
                              ("Decode, total", "decode_s", " s"), ("Preemptions (paused and restarted)", "preemptions", ""))]}}

    each = by_group(f("s5", "_memory_requests"), {mem[0]["mode"]: layouts[0], "paged": layouts[1]})
    if each:
        out["S5"]["charts"].insert(0, {"title": "How each phase varies from request to request", "caption": "Every request with the same amount of KV memory, reserved up front or handed out in pages.", "views": [
            boxes("Prefill per request", "memory layout", each, "prefill_s", "s", note=P1),
            boxes("Decode per request", "memory layout", each, "decode_s", "s", color=1, note=D1),
            boxes("Queue per request", "memory layout", each, "queue_s", "s", color=2, note=Q1),
            boxes("Time per output token (TPOT)", "memory layout", each, "tpot_ms", "ms", color=1),
            pcts("TTFT percentiles", "memory layout", each, "ttft_s", "s"),
            pcts("TPOT percentiles", "memory layout", each, "tpot_ms", "ms")]})

    s6, ag = read(f("s6", "_fraction")), read(f("s6", "_agent"))
    share = [f"{r['fraction']:.0%}" for r in s6]
    tot = {k: [sum(r[k] for r in ag if r["mode"] == m) / 1e3 for m in ("off", "on")] for k in ("ttft_ms", "decode_ms")}
    out["S6"] = {"charts": [
        {"title": "The more prompts share, the less there is to read", "views": [
            view("Time to first token (TTFT)", "share of the prompt that repeats", share, [("cache off", col(s6, "ttft_off_ms")), ("cache on", col(s6, "ttft_on_ms"))], "ms", "line"),
            view("Decode", "share of the prompt that repeats", share, [("cache off", col(s6, "decode_off_ms")), ("cache on", col(s6, "decode_on_ms"))], "ms", "line"),
            view("Speedup", "share of the prompt that repeats", share, [("time to first token, speedup", col(s6, "speedup"))], "×")]},
        {"title": "Agent conversations, all turns", "views": [
            view("Prefill vs decode", "prefix cache", ["Off", "On"], [("reading prompts (prefill)", tot["ttft_ms"]), ("generating (decode)", tot["decode_ms"])], "s", "stack")]}],
        "metrics": {"gain": True, "head": ["Shared part", "Average TTFT, cache off", "Average TTFT, cache on", "Gain"],
                    "rows": [[n, g(r["ttft_off_ms"], " ms"), g(r["ttft_on_ms"], " ms"), times(r["speedup"], 1)] for n, r in zip(share, s6)]
                    + [["Agent turns: total prefill", g(tot["ttft_ms"][0], " s"), g(tot["ttft_ms"][1], " s"), times(*tot["ttft_ms"])],
                       ["Agent turns: total decode", g(tot["decode_ms"][0], " s"), g(tot["decode_ms"][1], " s"), times(*tot["decode_ms"])]]}}

    out["S6"]["charts"] += repeats(f("s6", "_fraction_reps"), "share of the prompt that repeats", "How each phase varies from request to request",
                                   "Every request of the shared-prompt test except the first, which fills the cache.",
                                   lambda k: "{:.0%} shared\ncache {}".format(float(k.split(":")[0]), k.split(":")[1]), {"prefill": ("Prefill per request", 0), "decode": ("Decode per request", 1)})
    turns = {n: [r for r in ag if r["mode"] == m] for m, n in (("off", "Cache off"), ("on", "Cache on"))}
    out["S6"]["charts"].append({"title": "Agent conversations, turn by turn", "caption": "Every turn of every conversation, one at a time, so there is no queue.", "views": [
        boxes("Prefill per turn", "prefix cache", turns, "ttft_ms", "ms", note="Prefill per turn = first token − turn sent. "),
        boxes("Decode per turn", "prefix cache", turns, "decode_ms", "ms", color=1, note=D1),
        pcts("TTFT percentiles", "prefix cache", turns, "ttft_ms", "ms")]})

    lad = read(f("ladder"))
    names = [engine_label(r['engine']) for r in lad]
    hero = {"caption": CAPTIONS["M"][0], "title": f"What the GPU did: {words.get('ladder_requests', 100)} requests through every engine", "views": [
        view("Output throughput", "engine", names, [("output throughput", col(lad, "tok_s"))], "tokens/s"),
        view("Total prefill time", "engine", names, [("reading prompts (prefill)", col(lad, "prefill_s"))], "s"),
        view("Total decode time", "engine", names, [("generating (decode)", col(lad, "decode_s"))], "s", colors=[1]),
        view("Total prefill and decode", "engine", names, [("reading prompts (prefill)", col(lad, "prefill_s")), ("generating (decode)", col(lad, "decode_s"))], "s",
             log=True, note="Log scale: each gridline is 10 times the one below, so that both phases stay readable. Compare the numbers, not the bar heights."),
    ]}
    sent = json.loads((res / f"ladder_{tag}_workload.json").read_text())
    prompt = statistics.fmean(len(r["prompt"]) for r in sent)
    ladder_text = f"{prompt:.0f} tokens on average, or about {prompt + statistics.fmean(r['output'] for r in sent) / 2:.0f} counting the answer so far. "
    mine = by_group(f("ladder", "_requests"), {r["engine"]: n for r, n in zip(lad, names)})
    for name, e in zip(names, (r["engine"] for r in lad)):
        for r in mine.get(name, []):
            if r.get("prompt_tokens") is not None:
                r.update(request_use(Cost(model, gpu), r, cached=e != "m0"))
    cost_views = [] if not mine or "kv_mb" not in next(iter(mine.values()))[0] else [
        boxes("KV cache per request", "engine", mine, "kv_mb", "MB", color=2, note="All of the request's own tokens when it finished; the Prefix Cache engine stores shared text only once. "),
        boxes("Prefill compute per request", "engine", mine, "prefill_tflop", "trillion operations", note="Calculated from the request's own length, without tokens served from the prefix cache. ", log=True),
        boxes("Decode compute per request", "engine", mine, "decode_tflop", "trillion operations", color=1, note="Calculated from the request's own length. ", log=True)]
    user = {"title": "What one request experienced", "views": [
        boxes("Prefill per request", "engine", mine, "prefill_s", "s", note=P1, log=True),
        boxes("Decode per request", "engine", mine, "decode_s", "s", color=1, note=D1, log=True),
        boxes("Queue per request", "engine", mine, "queue_s", "s", color=2, note=Q1, log=True),
        boxes("Time to first token (TTFT)", "engine", mine, "ttft_s", "s", log=True),
        boxes("Time per output token (TPOT)", "engine", mine, "tpot_ms", "ms", color=1),
        boxes("Total time per request", "engine", mine, "total_s", "s", color=2, note="Total = last token − request sent. ", log=True),
        pcts("TTFT percentiles", "engine", mine, "ttft_s", "s", log=True),
        pcts("TPOT percentiles", "engine", mine, "tpot_ms", "ms"),
        *cost_views,
    ] if mine else [
        view("Time to first token (TTFT)", "engine", names, [("average time to first token (TTFT)", col(lad, "ttft_mean_ms", 1e-3))], "s", note="All requests arrive at once, so TTFT is mostly waiting in the queue."),
        view("Time per output token (TPOT)", "engine", names, [("average time per token (TPOT)", col(lad, "tpot_mean_ms"))], "ms", note="Time per token as one user sees it. Engines that run more requests at once share the GPU between them.")],
        "caption": f"The user's view: one value per request, for the same run as the figure before. Real prompts, {ladder_text} "
                   "The naive engine rereads all of it for every token, so compare its TPOT with its own charts at that length, not at 512 or 2,048. " + ("" if mine else "Averages only: this run did not save each request's own timings, so the spread is unknown.")}
    gains = {"gain": True, "head": ["Engine", "Output throughput", "Average TTFT", "Average TPOT", "Throughput vs previous", "Throughput vs naive"],
             "rows": [[n.replace("\n", " "), g(r["tok_s"], " tok/s"), g(r["ttft_mean_ms"] / 1e3, " s"), g(r["tpot_mean_ms"], " ms"),
                       f"{r['tok_s'] / lad[i - 1]['tok_s']:.2f}×" if i else "–", f"{r['tok_s'] / lad[0]['tok_s']:.1f}×"]
                      for i, (n, r) in enumerate(zip(names, lad))]}
    uses = phases(res, tag, Cost(model, gpu))
    steps = {"S0": ["s0"], "S1": ["s1"], "S2": ["s2"], "S3": ["s3"], "S4": ["s4_m3", "s4_m4"], "S5": ["s5"], "S6": ["s6"], "M": ["ladder"]}
    run = next(iter(res.glob(f"smoke_a/*{model}")), res)
    logs = {k: [(f", {SHORT[n.split('_')[1]]}" if len(v) > 1 else "", x) for n in v for x in (counters(run / f"{n}.dcgm.txt"), log(run / f"{n}.gpu.csv")) if x] for k, v in steps.items()}
    check, real = f("s1", "-check"), counters(run / "s1_check.dcgm.txt")
    if check.exists() and real and real["dram_median"] is not None:  # a long decode-only run: is the calculated bandwidth right?
        calc = statistics.median(r["mbu"] for r in read(check) if r["sweep"] == "decode") * 100
        out["S1"]["charts"].append({"title": "Is the calculated bandwidth right?", "caption": "One long answer, generated one token at a time. The two values are found independently.", "views": [
            view("Decode memory bandwidth", "method", ["Calculated (MBU)", "Measured by the GPU (DCGM)"], [("memory bandwidth used", [calc, real["dram_median"]])], "% of the GPU's peak",
                 note="Calculated = weights and KV read ÷ time ÷ peak, median step. Measured = median second in which the GPU was busy. The measured value also counts reads our formula leaves out.")]})
    for k in out:
        for chart, caption in zip([c for c in out[k]["charts"] if "caption" not in c], CAPTIONS[k], strict=True):
            chart["caption"] = caption
        out[k]["charts"] += gpu_charts(k, uses, logs[k])
    both = {"prefill": "prefill", "decode": "decode"}
    out["S3"]["charts"] += memory_chart(f("s3", "_memory"), "requests at once", lambda k: f"{k:.0f}", both, "Requests with equal prompts of 100 tokens.")
    out["S5"]["charts"] += memory_chart(f("s5", "_gpu_memory"), "KV memory layout and size", lambda k: {"contiguous": "Reserved", "paged": "Paged"}.get(k) or f"Paged\n{float(k) * 100:.3g}%", both, "200 requests sent at once.")
    out["S6"]["charts"] += memory_chart(f("s6", "_memory"), "test", lambda k: "{}\ncache {}".format(*(lambda a, b: ("agents" if a == "agent" else f"{float(a):.0%} shared", b))(*k.split(":"))), both, "One request at a time.")
    found = engine_counters(run / "ladder.dcgm.txt", [r["wall_s"] for r in lad])
    real_use = None
    if found:  # each engine's whole run, calculated and measured
        share = {(r["case"], r["phase"], k): r[k] for r in uses if r["study"] == "M" for k in ("compute", "bandwidth")}
        calc = lambda k: [100 * sum(share[r["engine"], ph, k] * r[f"{ph}_s"] for ph in ("prefill", "decode")) / r["wall_s"] for r in lad]  # noqa: E731
        real_use = {"title": "Our calculations against the GPU's own counters", "caption": "The same 100 requests, each engine's whole run. The calculated shares come from "
                    "timings and the model's size; the measured ones from NVIDIA DCGM, once per second.", "views": [
                        view("Memory speed", "engine", names, [("calculated (MBU)", calc("bandwidth")), ("measured: memory interface active", [m[2] for m in found])], "%", colors=[1, 4],
                             note="MBU counts only weights and KV read, so the measured value should be higher."),
                        view("Compute", "engine", names, [("calculated (MFU)", calc("compute")), ("measured: matrix units active", [m[1] for m in found])], "%", colors=[0, 4],
                             note="Not the same quantity: MFU compares with the GPU's top clock speed; the counter is the share of time the matrix units were busy, at whatever speed they ran.")]}
    lengths = {r["engine"]: engine_by_length(res, tag, Cost(model, gpu), r["engine"]) for r in lad}
    studies = make_steps(out, words, lad, mine, uses, logs, m4, kv, nice, f("ladder", "_memory"), lengths)
    where = {"S0": SHORT["m0"], "S1": SHORT["m1"], "S2": SHORT["m2"], "S3": SHORT["m3"], "S4": COMPARISON[2], "S5": SHORT["m5"], "S6": SHORT["m6"], "M0–M6": "All engines"}
    ran = [[where[r["study"]], SHORT[r["expected"]], f"tag {r['ran']}, commit {r['commit']}", "yes"] for r in read(f("engines"))] if f("engines").exists() else words["checks"]["ran"]
    cross = checks(res, tag)
    agree = {"engines": {"head": ["Study", "Engine it should measure", "Code it ran", "Same?"], "rows": ran},
             "cross": {"head": ["Number measured twice", "First test", "Second test", "Difference", "Within 5%?"],
                       "rows": [[r["check"], f"{r['first']}: {g(r['first_value'], ' ' + r['unit'])}", f"{r['second']}: {g(r['second_value'], ' ' + r['unit'])}",
                                 f"{r['gap']:+.1%}", "yes" if r["agree"] == "yes" else "NO"] for r in sorted(cross, key=lambda r: r["agree"] == "yes")]},
             "summary": f"{sum(r['agree'] == 'yes' for r in cross)} of {len(cross)} pairs agree. For restarted requests, the first number must not be below the second.",
             "known": words["checks"]["known"]}
    guide = {"metrics": {"head": ["Metric", "What it tells you", "How it is calculated", "Better"], "rows": METRICS},
             "engines": {"head": ["Name", "What it adds to the one before", "Code"], "rows": [[ENGINES[k], v, f"tag {k[:2]}"] for k, v in MEANS.items()]},
             "test": words["test"], "example": words["example"]}
    hero_memory = memory_chart(f("ladder", "_memory"), "engine", engine_label, {"prefill": "prefill", "decode": "decode"}, "The same 100 requests on every engine, over the whole run.")
    overview = lengths_overview(res, tag, Cost(model, gpu), ["m0", "m1", "m4", "m6fi"], "m6fi")
    use = {slug(COMPARISON[2]): mixed_use(uses, run, Cost(model, gpu)),
           **{slug(SHORT[r["engine"]]): engine_use(res, tag, Cost(model, gpu), r["engine"]) for r in lad}}
    return {"use": use, "comparison": comparison(res, tag, Cost(model, gpu), [r["engine"] for r in lad]), "counters": real_use, "overview": overview, "heroMemory": (hero_memory or [None])[0], "guide": guide, "checks": agree, "heroGpu": (gpu_charts("M", uses, logs["M"]) or [None])[0], **{k: words[k] for k in ("headline", "intro", "caveat", "next")}, "hero": hero, "user": user, "gains": gains, "studies": studies, "top": top}


def change(now, before, higher_is_better) -> str:
    if now is None or not before:
        return "–"
    r = now / before
    if 0.97 < r < 1.03:
        return "about the same"
    size = f"{r:.2f}×" if r < 100 else f"{r:.0f}×"
    return size if higher_is_better is None else f"{size}, {'better' if (r > 1) == higher_is_better else 'worse'}"


FAR = "The story so far"


def slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def make_steps(out, words, lad, mine, uses, logs, m4, kv, nice, memory_path, lengths) -> list[dict]:
    """The sections. An engine's section opens with the same 100 requests on it and on the engine before, then the engines so
    far; the rest is that engine's own study."""
    gpu_ = {(r["case"], r["phase"], k): r[k] for r in uses if r["study"] == "M" for k in ("compute", "bandwidth") if r[k] is not None}
    row = {r["engine"]: r for r in lad}
    order = list(row)
    metrics = [("Output throughput", " tok/s", True, lambda e: row[e]["tok_s"]), ("TTFT, average", " s", False, lambda e: row[e]["ttft_mean_ms"] / 1e3),
               ("TPOT, average", " ms", False, lambda e: row[e]["tpot_mean_ms"]),
               *[(f"{k} {n}", u, False, lambda e, n=n, q=q, m=m: stat(e, n, q, m)) for n, u, m in (("TTFT", " s", 1), ("TPOT", " ms", 1)) for k, q in (("p95", "p95"), ("p99", "p99"))],
               ("Total prefill time", " s", False, lambda e: row[e]["prefill_s"]), ("Total decode time", " s", False, lambda e: row[e]["decode_s"]),
               ("Requests running together", "", None, lambda e: row[e]["mean_running"]),
               *[(f"{n}, {ph}", "%", None, lambda e, ph=ph, k=k: (lambda v: None if v is None else v * 100)(gpu_.get((e, ph, k))))
                 for n, k in (("MFU", "compute"), ("MBU", "bandwidth")) for ph in ("prefill", "decode")],
               *[(f"KV cache holding text, {ph}", " GB", None, lambda e, ph=ph: held.get((e, ph), {}).get("kv_gb")) for ph in ("prefill", "decode")],
               *[(f"Peak GPU memory, {ph}", " GB", None, lambda e, ph=ph: held.get((e, ph), {}).get("peak_gb")) for ph in ("prefill", "decode")]]
    held = {(r["group"], r["phase"]): r for r in read(memory_path)} if memory_path.exists() else {}

    def stat(e, name, q, m):
        rows = mine.get(engine_label(e))
        return box((r["ttft_s" if name == "TTFT" else "tpot_ms"] for r in rows), m)[q] if rows else None

    def against(e, before) -> dict:
        rows = []
        for name, unit, better, get in metrics:
            now, old = get(e), get(before) if before else None
            if now is None and old is None:
                continue
            show = lambda v: "not measured" if v is None else g(v, unit)  # noqa: E731
            rows.append([name, *([show(old)] if before else []), show(now), *([change(now, old, better)] if before else [])])
        heads = [SHORT[x] for x in ([before] if before else []) + [e]]
        return {"gain": bool(before), "head": ["Metric", *heads, *(["Change"] if before else [])], "rows": rows}

    def so_far(e) -> dict:
        es = order[:order.index(e) + 1]
        names = [engine_label(x) for x in es]
        v = lambda get: [get(x) for x in es]  # noqa: E731
        far = lambda xs: max(xs) > 30 * min(xs)  # noqa: E731
        by = {m[0]: m[3] for m in metrics}
        views = []
        for label, unit, keys, colors in (
                ("Output throughput", "tokens/s", [("output throughput", "Output throughput")], [0]), ("TTFT", "s", [("average TTFT", "TTFT, average")], [0]),
                ("TPOT", "ms", [("average TPOT", "TPOT, average")], [0]), ("Prefill and decode time", "s", [("prefill", "Total prefill time"), ("decode", "Total decode time")], [0, 1]),
                ("MFU", "% of the GPU's peak", [("prefill", "MFU, prefill"), ("decode", "MFU, decode")], [0, 1]), ("Requests at once", "requests", [("average running together", "Requests running together")], [2]), ("MBU", "% of the GPU's peak", [("prefill", "MBU, prefill"), ("decode", "MBU, decode")], [0, 1]),
                ("KV cache size", "GB", [("prefill", "KV cache holding text, prefill"), ("decode", "KV cache holding text, decode")], [0, 1])):
            series = [(n, v(by[k])) for n, k in keys]
            known = [x for _, xs in series for x in xs if x]
            if known:
                log = unit == "s" and far(known)
                views.append(view(label, "engine", names, series, unit, colors=colors, log=log,
                                  note=("Log scale: each gridline is 10 times the one below. " if log else "") + ("A missing bar was not measured. " if any(x is None for _, xs in series for x in xs) else "")))
        return {"title": FAR, "views": views,
                "caption": "The same 100 requests, all sent at once, on every engine up to this one. TTFT and TPOT are averages over the requests; prefill and decode are totals for the whole run."}

    kernels = next(ch for ch in out["S5"]["charts"] if ch["title"] == "One decode step by attention kernel")
    out["S5"]["charts"].remove(kernels)
    shapes = sorted({k[1:] for k in kv})
    cols = [k for k in nice if any((k, *sh) in kv for sh in shapes)]
    five = [r for r in uses if r["study"] == "S4" and r["case"].startswith("Continuous")]
    kinds = ["long prompts", "short prompts"]
    pair = lambda k, m=1.0: [m4[f"a_{k}"] * m, m4[f"b_{k}"] * m]  # noqa: E731
    own = {
        "m4": {"charts": [{"title": "Continuous batching on real, mixed traffic", "caption": "200 real requests, about one per second, at most 4 running together. The split shows averages.", "views": [
            view("Where time goes", "request type", kinds, [("waiting in the queue", pair("queue_ms", 1e-3)), ("reading the prompt (prefill)", pair("prefill_ms", 1e-3)), ("generating (decode)", pair("decode_ms", 1e-3))], "s", "stack", colors=[2, 0, 1]),
            view("TTFT, median and p99", "request type", kinds, [("median (p50)", pair("ttft_p50_ms", 1e-3)), ("p99", pair("ttft_p99_ms", 1e-3))], "s", colors=[3, 5]),
            view("TPOT (p99)", "request type", kinds, [("p99", pair("tpot_p99_ms"))], "ms", ref={"name": "target", "value": 50}, colors=[5])]}]
            + gpu_charts("S4", five, logs["S4"][-1:]),
            "metrics": {"head": ["Request type", "TTFT, median", "TTFT, p99", "TPOT, p99", "Queue, average", "Prefill, average", "Decode, average"],
                        "rows": [[k, *(g(m4[f"{c}_{x}"] * m, u) for x, m, u in (("ttft_p50_ms", 1e-3, " s"), ("ttft_p99_ms", 1e-3, " s"), ("tpot_p99_ms", 1, " ms"), ("queue_ms", 1e-3, " s"),
                                                                                   ("prefill_ms", 1, " ms"), ("decode_ms", 1e-3, " s")))] for k, c in zip(kinds, "ab")]}},
        "m6fi": {"charts": [kernels], "metrics": {"head": ["One decode step", *(nice[k].replace("\n", " ") for k in cols)],
                 "rows": [[f"{x} request{'s' if x > 1 else ''}, {n:,} tokens each", *(g(kv[k, x, n], " ms") if (k, x, n) in kv else "–" for k in cols)] for x, n in shapes]}}}
    study = {"m0": out["S0"], "m1": out["S1"], "m2": out["S2"], "m3": out["S3"], "m5": out["S5"], "m6": out["S6"], **own}
    steps = []
    for i, e in enumerate(order):
        n, s = ORDER[e], study[e]
        steps.append({"n": n, "id": slug(SHORT[e]), "nav": SHORT[e], "title": ENGINES[e], **words[f"step{n}"], "against": against(e, order[i - 1] if i else None),
                      **s, "charts": ([so_far(e)] if i else []) + s["charts"] + lengths[e]})
    n, title, short = COMPARISON
    steps.append({"n": n, "id": slug(short), "nav": short, "title": title, **words[f"step{n}"], "against": None, **out["S4"]})
    return sorted(steps, key=lambda s: s["n"])


EXEC_CHARTS = {  # names.ORDER: [(chart title, views to keep)], one insight each in the text file's "exec"
    1: [("Without a cache, every token costs a full read of the text", ["Time per token"])],
    2: [("The cache keeps every later token cheap", ["Time per later token (decode)", "Time to first token (prefill)"]),
        ("How much of the GPU each phase uses", ["Compute utilization (MFU)", "Memory bandwidth utilization (MBU)"])],
    3: [("Load adds waiting, not GPU time", ["Queue, prefill, decode", "Time to first token (TTFT)"])],
    4: [("Batching multiplies speed while each request barely slows", ["Output throughput", "Prefill vs decode"])],
    5: [(FAR, ["Output throughput", "TTFT", "TPOT", "Prefill and decode time"])],
    6: [("Same 200 requests: static vs continuous batching", ["Where time goes", "Time to first token (p99)", "Inter-token latency (p99)"])],
    7: [(FAR, ["Requests at once", "Output throughput", "TPOT"])],
    8: [("The more prompts share, the less there is to read", ["Time to first token (TTFT)", "Speedup"]), (FAR, ["Output throughput", "Prefill and decode time"])],
    9: [("One decode step by attention kernel", ["8 requests, 1,024 tokens each"]), (FAR, ["TPOT", "Output throughput", "MBU"])],
}


CROSSCHECK_LENGTHS = {"617", "646", "617 tokens", "646 tokens"}  # measured only to compare two studies; noise in a demo


def without(v: dict, drop: set) -> dict:
    keep = [i for i, x in enumerate(v["labels"]) if x not in drop]
    return {**v, "labels": [v["labels"][i] for i in keep], "series": [{**x, "values": [x["values"][i] for i in keep]} for x in v["series"]]}


def note_keys(page: dict) -> dict:
    """A lasting name for every chart of the short report. The reader's notes are saved under it, so never change one: a chart's
    number and title may change, its key may not."""
    for name in ("hero", "spread", "use"):
        if page.get(name):
            page[name]["key"] = f"summary-{name}"
    for section, charts in [(s["id"], s["charts"]) for s in page["studies"]] + [("text-length", (page.get("lengths") or {}).get("charts", []))]:
        for i, ch in enumerate(charts, 1):
            ch["key"] = f"{section}-{ch.get('key', i)}"
    return page


def executive(full: dict, words: dict, lad: list[dict]) -> dict:
    """The demo version: per engine one line, three numbers, the charts that carry the finding, one takeaway."""
    text = words["exec"]
    row = {ORDER[r["engine"]]: r for r in lad}
    order = sorted(row)

    def pick(step, n, title, labels, insight) -> dict:
        chart = next(c for c in step["charts"] if c["title"] == title)
        views = [without(dict(v, note=""), CROSSCHECK_LENGTHS) for want in labels for v in chart["views"] if v["label"] == want]
        assert len(views) == len(labels), (n, title, labels)
        return {"title": insight["says"], "caption": insight["shows"], "views": views}

    def numbers(n) -> list[dict]:
        now, old = row[n], row.get(order[order.index(n) - 1]) if n > 1 else None
        out = []
        for name, key, m, unit, up in (("Output throughput", "tok_s", 1, " tok/s", True), ("Time to first token", "ttft_mean_ms", 1e-3, " s", False), ("Time per token", "tpot_mean_ms", 1, " ms", False)):
            verdict = change(now[key], old[key], up) if old else ""
            out.append({"name": name, "value": g(now[key] * m, unit), "was": f"was {g(old[key] * m, unit)}" if old else "baseline",
                        "good": None if "," not in verdict else verdict.endswith("better")})
        return out

    steps = []
    for s in full["studies"]:
        n = s["n"]
        t = text["steps"][str(n)]
        steps.append({"id": s["id"], "nav": s["nav"], "title": s["title"], "what": t["what"], "takeaway": t["takeaway"], "kpis": t.get("kpis") or numbers(n),
                      "charts": [pick(s, n, title, labels, i) for (title, labels), i in zip(EXEC_CHARTS[n], t["insights"], strict=True)] + [ch for ch in [full["use"].get(s["id"])] if ch]})
    last = full["studies"][-1]
    shown = lambda chart, says, labels=None: {"title": says["says"], "caption": says["shows"], "views": [  # noqa: E731
        dict(v, note="") for v in chart["views"] if labels is None or v["label"] in labels]}
    spread = shown(full["user"], text["spread"], ["Time to first token (TTFT)", "Time per output token (TPOT)", "Prefill per request", "Decode per request"]) if "spread" in text else None
    if spread:  # the two times a user notices first
        spread["views"].sort(key=lambda v: "per request" in v["label"])
    by_len = {"what": text["lengths"]["what"], "takeaway": text["lengths"]["takeaway"],
              "charts": [shown(ch, i) for ch, i in zip(full["overview"], text["lengths"]["insights"], strict=True)]} if "lengths" in text and full["overview"] else None
    hero = pick(last, order[-1], FAR, ["Output throughput", "TTFT", "TPOT", "Prefill and decode time"], text["hero"])
    return note_keys(lead_with_comparison({"exec": True, "summary": text.get("summary"), "headline": text["headline"], "intro": text["intro"], "kpis": text["kpis"], "terms": text["terms"], "hero": hero, "spread": spread, "lengths": by_len, "studies": steps,
            "learned": text["learned"], "next": text["next"], "status": text["status"]}, full["comparison"]))


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive HTML report from a run's results")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--model", choices=sorted(SHAPES), required=True)
    p.add_argument("--gpu", choices=sorted(GPUS), required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="the short report")
    p.add_argument("--full", type=Path, help="also write the detailed report here")
    args = p.parse_args()
    words = json.loads(args.text.read_text())
    full = build(args.results, args.tag, words, args.model, args.gpu)
    page = Path(__file__).with_name("report_template.html").read_text()
    for out, content in ((args.out, executive(full, words, read(args.results / f"ladder_{args.tag}.csv"))), (args.full, full)):
        if out:
            numbered = re.findall(r"[^\"]*\b[Ss]teps? \d[^\"]*|[^\"]*\bnine steps[^\"]*", json.dumps(content, ensure_ascii=False), re.I)
            if numbered:
                raise SystemExit("Call engines by name, not by step number:\n  " + "\n  ".join(numbered))
            data = json.dumps(content, ensure_ascii=False).replace("</", "<\\/")
            out.write_text(page.replace("__TITLE__", words["title"]).replace("__DATA__", data))
            print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
