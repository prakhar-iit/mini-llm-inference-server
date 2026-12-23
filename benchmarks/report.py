"""One interactive HTML report from a run's result files: S0-S6 and the m0-m6 ladder.

Charts and metric tables are computed here from the CSVs. The words (questions, what worked, what didn't, findings,
learnings) come from a JSON file, because they need someone to read the results: {"title", "headline", "intro",
"caveat", "next": [...], "S0": {"title", "setup", "questions", "worked", "didnt", "findings", "learnings"}, ...}.

    python benchmarks/report.py --results results/session_a --tag smoke-Llama-3.2-3B --model Llama-3.2-3B --gpu l4 \
        --text results/session_a/report_text.json --out results/session_a/report.html
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from gpu_use import GPUS, SHAPES, Cost, log, phases
from names import ENGINES, STUDIES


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


def view(label, x, labels, series, unit, type="bar", **kw) -> dict:
    unit = {"s": "seconds", "ms": "milliseconds"}.get(unit, unit)
    return {"label": label, "x": x, "labels": [str(v) for v in labels], "unit": unit, "type": type,
            "series": [{"name": n, "values": v} for n, v in series], **kw}


# What each figure shows and which statistic it plots, in figure order per section; the page adds "Figure N."
CAPTIONS = {
    "M": ["The same requests, all sent at once, run through every engine. Prefill time is the total spent reading prompts; decode "
          "time is the total spent generating. Time to first token and time per token are averages over all requests."],
    "S0": ["Time to generate one token when the whole text is reread every time (median of repeated runs), and the total time to "
           "generate a short answer (one run)."],
    "S1": ["The same text lengths with and without the KV cache. Times are medians of repeated runs."],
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


def gpu_charts(study: str, uses: list[dict], logs: list[tuple[str, dict]]) -> list[dict]:
    """The GPU chart of one study: compute and bandwidth by phase, then the once-per-second log if there is one."""
    mine = [r for r in uses if r["study"] == study]
    cases = list(dict.fromkeys(r["case"] for r in mine))
    views = []
    for key, name in (("compute", "Compute used"), ("bandwidth", "Memory bandwidth used")):
        got = {(r["case"], r["phase"]): r[key] for r in mine if r[key] is not None}
        series = [(label, [None if (c, ph) not in got else got[c, ph] * 100 for c in cases])
                  for ph, label in (("prefill", "reading prompts (prefill)"), ("decode", "generating (decode)"))
                  if any((c, ph) in got for c in cases)]
        if series:
            labels = [f"{c[:2].upper()}{' fast' if c == 'm6fi' else ''}\n{ENGINES[c]}" if c in ENGINES else c.replace(", ", "\n", 1) for c in cases]
            views.append(view(name, "engine" if study == "M" else "test", labels, series, "% of the GPU's peak",
                              colors=[int(s[0].startswith("generating")) for s in series],
                              note=("Generating (decode) only. " if len(series) == 1 and series[0][0].startswith("gen") else "")
                              + "Share of the GPU's top speed, calculated from the saved timings; estimates where requests overlap. "
                                "A missing bar was not measured."))
    for name, g_ in logs:
        for key, label, unit in (("busy", "GPU busy", "% of the time"), ("power", "Power", "watts"), ("memory", "Memory", "GB")):
            views.append(view(f"{label} over time{name}", "seconds since the start", g_["seconds"], [(label, g_[key])], unit, "line",
                              note=f"Average {g_['busy_mean']:.0f}% busy and {g_['power_mean']:.0f} W; peak memory {g_['memory_peak']:.1f} GB."))
    where = "every engine in Figure 1" if study == "M" else f"study {study}"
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
        view("Later tokens", "text length (tokens)", lens, [("no cache (S0)", [step0[n] for n in lens]), ("KV cache (S1)", [itl1[n] for n in lens])], "ms"),
        view("First token", "text length (tokens)", lens, [("no cache (S0)", [step0[n] for n in lens]), ("KV cache (S1)", [ttft1[n] for n in lens])], "ms"),
        view("GPU use in prefill", "prompt length (tokens)", [int(r["tokens"]) for r in pre], [("compute used", col(pre, "mfu", 100))], "% of peak")]}],
        "metrics": {"gain": True, "head": ["Text length", "Time to first token (prefill)", "Each later token (decode)", "Decode vs no cache"],
                    "rows": [[f"{n:,} tokens", g(ttft1[n], " ms"), g(itl1[n], " ms"), times(step0[n], itl1[n]) + " faster"] for n in lens]}}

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
        view("Queue, prefill, decode", "load (share of capacity)", rhos, [("waiting in the queue", col(q, "queue_ms")), ("reading prompts (prefill)", col(q, "prefill_ms")), ("generating (decode)", col(q, "decode_ms"))], "ms", "stack"),
        view("Wait vs theory", "load (share of capacity)", rhos, [("measured", col(q, "mean_wait_ms")), ("queueing theory (M/D/1)", col(q, "mdl_predicted_wait_ms"))], "ms", "line"),
        view("Time to first token", "load (share of capacity)", rhos, [("median", col(q, "ttft_p50_ms")), ("slowest 1%", col(q, "ttft_p99_ms"))], "ms", "line", ref={"name": "target", "value": 1000})]}],
        "metrics": {"head": ["Load", "Queue", "Prefill", "Decode", "First token, typical", "First token, slowest 1%"],
                    "rows": [["Idle server", g(over["queue"], " ms"), g(over["prefill"], " ms"), "1 token only", g(over["client_ttft"], " ms"), "–"]]
                    + [[n, *(g(r[k], " ms") for k in ("queue_ms", "prefill_ms", "decode_ms", "ttft_p50_ms", "ttft_p99_ms"))] for n, r in zip(rhos, q)]}}

    s3, mixed = read(f("s3")), read(f("s3", "_mixed"))
    b = [int(r["batch"]) for r in s3]
    out["S3"] = {"charts": [{"title": "Batching multiplies speed while each request barely slows", "views": [
        view("Total speed", "requests at once", b, [("measured", col(s3, "tok_s")), ("perfect scaling", [s3[0]["tok_s"] * x for x in b])], "tokens/s", "line"),
        view("Prefill vs decode step", "requests at once", b, [("prefill, whole batch", col(s3, "prefill_ms")), ("one decode step", col(s3, "step_ms"))], "ms", "line"),
        view("Cost per request", "requests at once", b, [("prefill per prompt", [r["prefill_ms"] / r["batch"] for r in s3]), ("decode per token", [r["step_ms"] / r["batch"] for r in s3])], "ms", "line", log=True)]}],
        "metrics": {"gain": True, "head": ["Requests at once", "Prefill, whole batch", "Time per token", "Total speed", "Gain"],
                    "rows": [[x, g(r["prefill_ms"], " ms"), g(r["step_ms"], " ms"), g(r["tok_s"], " tok/s"), times(r["tok_s"], s3[0]["tok_s"])] for x, r in zip(b, s3)]
                    + [["200 mixed requests: median wait", "–", "–", g(statistics.median(r["queue_wait_s"] for r in mixed), " s"), "–"]]}}

    m3, m4 = read(f("s4", "-m3"))[0], read(f("s4", "-m4"))[0]
    both, names = [m3, m4], ["Static (M3)", "Continuous (M4)"]
    stages = [("waiting in the queue", "queue_ms"), ("reading the prompt (prefill)", "prefill_ms"), ("generating (decode)", "decode_ms")]
    kinds = ["long prompts", "short prompts"]
    lat = lambda k, m=1.0: [(n, [r[f"a_{k}"] * m, r[f"b_{k}"] * m]) for n, r in zip(names, both)]  # noqa: E731
    rows4 = [("Finished requests per second", "requests_s", "", 1), ("Output speed", "output_tok_s", " tok/s", 1),
             ("Requests/s meeting both targets", "goodput_req_s", "", 1), ("Time to first token, typical, short prompts", "b_ttft_p50_ms", " s", 1e-3),
             ("Time to first token, slowest 1%, short prompts", "b_ttft_p99_ms", " s", 1e-3), ("Time to first token, slowest 1%, long prompts", "a_ttft_p99_ms", " s", 1e-3),
             ("Time per token, slowest 1%, short prompts", "b_tpot_p99_ms", " ms", 1), ("Gap between tokens, slowest 1%", "b_itl_p99_ms", " ms", 1),
             *[(f"{s.capitalize()}, short prompts (mean)", f"b_{k}", " s", 1e-3) for s, k in stages]]
    out["S4"] = {"charts": [{"title": "Same 200 requests: static vs continuous batching", "views": [
        view("Where time goes", "average request", [f"{n}\n{k}" for k in kinds for n in names],
             [(s, [r[f"{c}_{k}"] / 1e3 for c in "ab" for r in both]) for s, k in stages], "s", "stack"),
        view("Time to first token, slowest 1%", "request type", kinds, lat("ttft_p99_ms", 1e-3), "s"),
        view("Time per token, slowest 1%", "request type", kinds, lat("tpot_p99_ms"), "ms", ref={"name": "target", "value": 50}),
        view("Output speed", "engine", names, [("speed", col(both, "output_tok_s"))], "tokens/s"),
        view("Gaps between tokens", "short prompts, slowest 1%", names, [("gap", col(both, "b_itl_p99_ms"))], "ms")]}],
        "metrics": {"gain": True, "head": ["Metric", "Static (M3)", "Continuous (M4)", "M4 ÷ M3"],
                    "rows": [[n, g(m3[k] * m, u), g(m4[k] * m, u), f"{m4[k] / m3[k]:.2f}×"] for n, k, u, m in rows4]}}

    mem, pr, ker = read(f("s5", "_memory")), read(f("s5", "_pressure")), read(f("s5", "_kernels"))
    fa = f("s5", "-fa_kernels")
    ker += [r for r in read(fa) if r["backend"] == "flash_attn"] if fa.exists() else []
    shapes = list(dict.fromkeys((int(r["batch"]), int(r["context"])) for r in ker))
    nice = {"contiguous": "M4 contiguous", "torch_ref": "M5 reference", "flashinfer": "FlashInfer", "flash_attn": "flash-attn"}
    kv = {(r["backend"], int(r["batch"]), int(r["context"])): r["step_ms"] for r in ker}
    pool = [f"{r['fraction'] * 100:.3g}%" for r in pr]
    kernel_views = [view(f"{x} request{'s' if x > 1 else ''}, {c:,} tokens each", "attention kernel", [n for k, n in nice.items() if (k, x, c) in kv],
                         [("decode step", [kv[k, x, c] for k in nice if (k, x, c) in kv])], "ms") for x, c in shapes]
    out["S5"] = {"charts": [
        {"title": "Same KV memory: reserved vs paged", "views": [
            view("Output speed", "memory layout", ["Reserved (M4)", "Paged (M5)"], [("speed", col(mem, "output_tok_s"))], "tokens/s"),
            view("Requests at once", "memory layout", ["Reserved (M4)", "Paged (M5)"], [("average running", col(mem, "mean_running"))], "requests"),
            view("Prefill vs decode", "memory layout", ["Reserved (M4)", "Paged (M5)"], [("reading prompts (prefill)", col(mem, "prefill_s")), ("generating (decode)", col(mem, "decode_s"))], "s", "stack")]},
        {"title": "Shrinking the KV memory", "views": [
            view("Output speed", "KV memory (share of 1 GB)", pool, [("speed", col(pr, "output_tok_s"))], "tokens/s", "line"),
            view("Prefill vs decode", "KV memory (share of 1 GB)", pool, [("prefill, redone work included", col(pr, "prefill_s")), ("generating (decode)", col(pr, "decode_s"))], "s", "stack"),
            view("Paused requests", "KV memory (share of 1 GB)", pool, [("pauses", col(pr, "preemptions"))], "pauses"),
            view("Time to first token, slowest 1%", "KV memory (share of 1 GB)", pool, [("time to first token", col(pr, "ttft_p99_s"))], "s", "line")]},
        {"title": "One decode step by attention kernel", "views": kernel_views[::-1]}],
        "metrics": {"gain": True, "head": ["Metric", "Reserved (M4)", "Paged (M5)", "Paged ÷ reserved"],
                    "rows": [[n, g(mem[0][k], u), g(mem[1][k], u), f"{mem[1][k] / mem[0][k]:.2f}×" if mem[0][k] else "–"] for n, k, u in
                             (("Output speed", "output_tok_s", " tok/s"), ("Requests running, average", "mean_running", ""), ("Time to first token, typical", "ttft_p50_s", " s"),
                              ("Time to first token, slowest 1%", "ttft_p99_s", " s"), ("Gap between tokens, median", "itl_p50_ms", " ms"), ("Prefill, total", "prefill_s", " s"),
                              ("Decode, total", "decode_s", " s"), ("Paused and redone", "preemptions", ""))]}}

    s6, ag = read(f("s6", "_fraction")), read(f("s6", "_agent"))
    share = [f"{r['fraction']:.0%}" for r in s6]
    tot = {k: [sum(r[k] for r in ag if r["mode"] == m) / 1e3 for m in ("off", "on")] for k in ("ttft_ms", "decode_ms")}
    out["S6"] = {"charts": [
        {"title": "The more prompts share, the less there is to read", "views": [
            view("Time to first token", "share of the prompt that repeats", share, [("cache off", col(s6, "ttft_off_ms")), ("cache on", col(s6, "ttft_on_ms"))], "ms", "line"),
            view("Decode", "share of the prompt that repeats", share, [("cache off", col(s6, "decode_off_ms")), ("cache on", col(s6, "decode_on_ms"))], "ms", "line"),
            view("Speedup", "share of the prompt that repeats", share, [("time to first token, speedup", col(s6, "speedup"))], "×")]},
        {"title": "Agent conversations, all turns", "views": [
            view("Prefill vs decode", "prefix cache", ["Off", "On"], [("reading prompts (prefill)", tot["ttft_ms"]), ("generating (decode)", tot["decode_ms"])], "s", "stack")]}],
        "metrics": {"gain": True, "head": ["Shared part", "First token, cache off", "First token, cache on", "Gain"],
                    "rows": [[n, g(r["ttft_off_ms"], " ms"), g(r["ttft_on_ms"], " ms"), times(r["speedup"], 1)] for n, r in zip(share, s6)]
                    + [["Agent turns: total prefill", g(tot["ttft_ms"][0], " s"), g(tot["ttft_ms"][1], " s"), times(*tot["ttft_ms"])],
                       ["Agent turns: total decode", g(tot["decode_ms"][0], " s"), g(tot["decode_ms"][1], " s"), times(*tot["decode_ms"])]]}}

    lad = read(f("ladder"))
    names = [f"{r['engine'][:2].upper()}{' fast' if r['engine'] == 'm6fi' else ''}\n{ENGINES[r['engine']]}" for r in lad]
    hero = {"caption": CAPTIONS["M"][0], "title": f"The same {words.get('ladder_requests', 100)} requests through every engine", "views": [
        view("Output speed", "engine", names, [("speed", col(lad, "tok_s"))], "tokens/s"),
        view("Prefill time", "engine", names, [("reading prompts (prefill)", col(lad, "prefill_s"))], "s"),
        view("Decode time", "engine", names, [("generating (decode)", col(lad, "decode_s"))], "s", colors=[1]),
        view("Prefill and decode side by side", "engine", names, [("reading prompts (prefill)", col(lad, "prefill_s")), ("generating (decode)", col(lad, "decode_s"))], "s",
             log=True, note="Log scale: each gridline is 10 times the one below, so that both phases stay readable. Compare the numbers, not the bar heights."),
        view("Time to first token", "engine", names, [("average time to first token (TTFT)", col(lad, "ttft_mean_ms", 1e-3))], "s", note="All requests arrive at once, so TTFT is mostly waiting in the queue."),
        view("Time per token", "engine", names, [("average time per token (TPOT)", col(lad, "tpot_mean_ms"))], "ms", note="Time per token as one user sees it. Engines that run more requests at once share the GPU between them.")]}
    gains = {"gain": True, "head": ["Engine", "Name", "Speed", "Average time to first token", "Average time per token", "vs previous", "vs M0"],
             "rows": [[n.split("\n")[0], n.split("\n")[1], g(r["tok_s"], " tok/s"), g(r["ttft_mean_ms"] / 1e3, " s"), g(r["tpot_mean_ms"], " ms"),
                       f"{r['tok_s'] / lad[i - 1]['tok_s']:.2f}×" if i else "–", f"{r['tok_s'] / lad[0]['tok_s']:.1f}×"]
                      for i, (n, r) in enumerate(zip(names, lad))]}
    uses = phases(res, tag, Cost(model, gpu))
    steps = {"S0": ["s0"], "S1": ["s1"], "S2": ["s2"], "S3": ["s3"], "S4": ["s4_m3", "s4_m4"], "S5": ["s5"], "S6": ["s6"], "M": ["ladder"]}
    run = next(iter(res.glob(f"smoke_a/*{model}")), res)
    logs = {k: [(f", {n.split('_')[1].upper()}" if len(v) > 1 else "", x) for n in v if (x := log(run / f"{n}.gpu.csv"))] for k, v in steps.items()}
    for k in out:
        for chart, caption in zip(out[k]["charts"], CAPTIONS[k], strict=True):
            chart["caption"] = caption
        out[k]["charts"] += gpu_charts(k, uses, logs[k])
    studies = [{"id": k.lower(), "nav": f"{k} {STUDIES[k]}", **words[k], **out[k], "title": f"{k}: {STUDIES[k]}"} for k in out]
    return {"heroGpu": (gpu_charts("M", uses, logs["M"]) or [None])[0], **{k: words[k] for k in ("headline", "intro", "caveat", "next")}, "hero": hero, "gains": gains, "studies": studies, "top": top}


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive HTML report from a run's results")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--model", choices=sorted(SHAPES), required=True)
    p.add_argument("--gpu", choices=sorted(GPUS), required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    words = json.loads(args.text.read_text())
    data = json.dumps(build(args.results, args.tag, words, args.model, args.gpu), ensure_ascii=False).replace("</", "<\\/")
    page = Path(__file__).with_name("report_template.html").read_text()
    args.out.write_text(page.replace("__TITLE__", words["title"]).replace("__DATA__", data))
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
