"""How much of the GPU each phase of each study uses, from the saved results (no GPU or torch needed).

Two shares of the GPU's peak, with S1's formulas: compute (FLOPs done / peak FLOP/s, "MFU") and memory bandwidth (weights
and KV read / peak bytes/s, "MBU"). They say more than nvidia-smi's "GPU busy", which only means that something was
running. Bandwidth in prefill counts the weights read once per pass and the KV written, so it is a minimum: numbers the
GPU spills and reloads between layers are not counted. `counters` reads what the hardware measured (DCGM), where a run
logged it. A result that doesn't hold what a share needs gives None, never a guess.

    python benchmarks/gpu_use.py --results results/session_a --tag smoke-Llama-3.2-3B --model Llama-3.2-3B --gpu l4
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

# bf16 dense peak FLOP/s and memory bandwidth (bytes/s), as in the plan's GPU table.
GPUS = {"l4": (121e12, 300e9), "a100-40": (312e12, 1.56e12), "a100-80": (312e12, 2.04e12), "h100": (989e12, 3.35e12)}
SHAPES = {  # hidden, ffn, layers, heads, kv heads, head dim, vocab
    "Llama-3.2-3B": (3072, 8192, 28, 24, 8, 128, 128256),
    "Llama-3.1-8B": (4096, 14336, 32, 32, 8, 128, 128256),
}


@dataclass
class Cost:
    """S1's CostModel from the model's shape alone; bf16, so 2 bytes per number."""

    model: str
    gpu: str

    def __post_init__(self) -> None:
        d, ffn, self.layers, heads, kv, hd, vocab = SHAPES[self.model]
        self.d = d
        self.layer_params = self.layers * (d * heads * hd + 2 * d * kv * hd + heads * hd * d + 3 * d * ffn)
        self.head_params = vocab * d
        self.weight_bytes = 2 * (self.layer_params + self.head_params)
        self.kv_bytes = 2 * 2 * self.layers * kv * hd  # K and V, per token
        self.peak_flops, self.peak_bw = GPUS[self.gpu]

    def read_flops(self, n: float, cached: float = 0, all_logits: bool = False) -> float:
        """Read one prompt of n tokens, `cached` of them served from the prefix cache."""
        new = n - cached
        return (2 * self.layer_params * new + 2 * self.head_params * (new if all_logits else 1)
                + 2 * (n * n - cached * cached) * self.d * self.layers)

    def prefill(self, flops: float, seconds: float, passes: float | None = None, tokens: float = 0) -> dict:
        """`tokens` read (and their KV written) in `passes` passes; without `passes` the bandwidth isn't known."""
        moved = None if passes is None else passes * self.weight_bytes + tokens * self.kv_bytes
        return {"compute": flops / seconds / self.peak_flops,
                "bandwidth": None if moved is None else moved / seconds / self.peak_bw}

    def decode(self, tokens: float, steps: float, ctx: float, seconds: float) -> dict:
        """`tokens` generated in `steps` passes, each at about `ctx` tokens of text."""
        flops = tokens * (2 * (self.layer_params + self.head_params) + 4 * ctx * self.d * self.layers)
        return {"compute": flops / seconds / self.peak_flops,
                "bandwidth": (steps * self.weight_bytes + tokens * ctx * self.kv_bytes) / seconds / self.peak_bw}


def read(path: Path) -> list[dict]:
    def conv(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v or None

    with open(path) as fh:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def phases(res: Path, tag: str, c: Cost, s5_prompt: int = 100, s6_prompt: int = 1024) -> list[dict]:
    """Rows of {study, case, phase, compute, bandwidth}; the last two are shares of the GPU's peak (0-1) or None."""
    rows = []

    def add(study, case, phase, use):
        rows.append({"study": study, "case": case, "phase": phase, **use})

    f = lambda s, x="": res / f"{s}_{tag}{x}.csv"  # noqa: E731
    for r in read(f("s0")):
        if r["kind"] == "step_time":  # without a cache every step is a prefill, and the head runs on every position
            add("S0", f"{r['x']:,.0f} tokens", "prefill", c.prefill(c.read_flops(r["x"], all_logits=True), r["seconds"], 1))

    s1 = [r for r in read(f("s1")) if r["sweep"] == "prefill"]
    for r in s1:
        n = r["tokens"]
        add("S1", f"{n:,.0f} tokens", "prefill", c.prefill(c.read_flops(n), r["ttft_ms"] / 1e3, 1, n))
        add("S1", f"{n:,.0f} tokens", "decode", c.decode(1, 1, n, r["itl_ms"] / 1e3))

    q: dict = {}
    for r in read(f("s2")):
        if r["part"] == "queueing":
            rho, k = r["key"].split(":")
            q.setdefault(rho.split("=")[1], {})[k] = r["value"]
    for rho, r in q.items():  # 128 tokens in, 8 out, one request at a time
        case = f"{float(rho):.0%} load"
        add("S2", case, "prefill", c.prefill(c.read_flops(128), r["prefill_ms"] / 1e3, 1, 128))
        add("S2", case, "decode", c.decode(7, 7, 132, r["decode_ms"] / 1e3))

    for r in read(f("s3")):
        b = r["batch"]
        case = f"{b:.0f} at once"
        add("S3", case, "prefill", c.prefill(b * c.read_flops(100), r["prefill_ms"] / 1e3, 1, b * 100))
        add("S3", case, "decode", c.decode(b, 1, 116, r["step_ms"] / 1e3))

    # S4 with the server's step log: every step's work and time. Padding is not counted as work.
    run = next(iter(res.glob(f"smoke_a/*{c.model}")), res)
    # Without it, S4 comes from the client, which doesn't see the engine's steps: a request's n - 1 later tokens took n - 1 passes, so
    # bandwidth while it generated is at least those passes' weights. Its prefill shared a batch, so no compute share.
    for t, name in (("-m3", "Static batching"), ("-m4", "Continuous batching")):
        steps = run / f"s4{t.replace('-', '_')}_steps.jsonl"
        if steps.exists():
            add_steps(add, c, name, [json.loads(x) for x in steps.read_text().splitlines()])
            continue
        r = read(f("s4", t))[0]
        for cls, kind, out in (("a", "long prompts", 50), ("b", "short prompts", 128)):
            use = (out - 1) * c.weight_bytes / (r[f"{cls}_decode_ms"] / 1e3) / c.peak_bw
            add("S4", f"{name}, {kind}", "decode", {"compute": None, "bandwidth": use})

    def s5(r, case, requests=200):
        pre = requests * s5_prompt + r["recomputed_tokens"]  # ~100 tokens per read
        add("S5", case, "prefill", c.prefill(pre / s5_prompt * c.read_flops(s5_prompt), r["prefill_s"], r.get("prefill_steps"), pre))
        tokens = r["output_tok_s"] * r["wall_s"] - requests - r["preemptions"]  # each read also gives one token
        steps = r.get("decode_steps") or tokens / r["mean_running"]
        add("S5", case, "decode", c.decode(tokens, steps, s5_prompt + 68, r["decode_s"]))

    for r, case in zip(read(f("s5", "_memory")), ("Reserved memory", "Paged memory")):
        s5(r, case)
    for r in read(f("s5", "_pressure"))[1:]:  # the first is the paged run above
        s5(r, f"Paged, {r['fraction'] * 100:.3g}% of memory")

    for r in read(f("s6", "_fraction")):
        case = f"{r['fraction']:.0%} shared, cache "
        for m in ("off", "on"):
            add("S6", case + m, "prefill", c.prefill(c.read_flops(s6_prompt, r[f"cached_{m}"]), r[f"ttft_{m}_ms"] / 1e3, 1, s6_prompt - r[f"cached_{m}"]))
            add("S6", case + m, "decode", c.decode(7, 7, s6_prompt + 4, r[f"decode_{m}_ms"] / 1e3))

    reqs = json.loads(f("ladder").with_name(f"ladder_{tag}_workload.json").read_text())
    lens = [(len(r["prompt"]), r["output"]) for r in reqs]
    ctx = sum(n + o / 2 for n, o in lens) / len(lens)
    for r in read(f("ladder")):
        e = r["engine"]
        cached = r.get("cached_tokens")
        if not e.startswith("m6") or cached is not None:
            share = (cached or 0) / len(lens)
            add("M", e, "prefill", c.prefill(sum(c.read_flops(n, share) for n, _ in lens), r["prefill_s"],
                                             r.get("prefill_steps") or (len(lens) if e in ("m0", "m1", "m2") else None),
                                             0 if e == "m0" else sum(n for n, _ in lens) - (cached or 0)))
        else:  # how much the prefix cache served wasn't recorded
            add("M", e, "prefill", {"compute": None, "bandwidth": None})
        tokens = r["output_tokens"] - len(lens) - r["preemptions"]
        if e == "m0":  # every later token rereads the text
            flops = sum(c.read_flops(n + i, all_logits=True) for n, o in lens for i in range(1, o))
            add("M", e, "decode", c.prefill(flops, r["decode_s"], sum(o - 1 for _, o in lens)))
        elif e == "m3" and not r.get("decode_steps"):  # "running" counts finished rows here, so steps can't be derived
            add("M", e, "decode", {"compute": None, "bandwidth": None})
        else:
            add("M", e, "decode", c.decode(tokens, r.get("decode_steps") or tokens / r["mean_running"], ctx, r["decode_s"]))
    return rows


def step_use(c: Cost, rows: list[dict], cached: bool = True) -> list[dict]:
    """`*_steps.csv` rows with each step's own share of the GPU's peak added. `cached=False`: the engine without a KV cache,
    where every step reads all the text. Same estimates as `phases`: a step's texts count as equally long."""
    out = []
    for r in rows:
        s, n = r["ms"] / 1e3, r["requests"]
        if not cached:
            use = c.prefill(c.read_flops(r["text_tokens"], all_logits=True), s, 1)
        elif r["phase"] == "prefill":
            use = c.prefill(n * c.read_flops(r["prefill_tokens"] / n), s, 1, r["prefill_tokens"])
        else:
            use = c.decode(r["decode_tokens"], 1, r["text_tokens"] / n, s)
        out.append({**r, **{k: v and v * 100 for k, v in use.items()}})
    return out


def request_use(c: Cost, r: dict, cached: bool = True) -> dict:
    """What one request cost, from its own lengths: operations in each phase (TFLOP) and its KV when it finished (MB).
    Requests in a batch share the GPU, so a share of its peak exists per step (`step_use`), not per request."""
    n, out = r["prompt_tokens"], r["output_tokens"]
    if cached:
        pre, kv = c.read_flops(n, r["cached_tokens"]), (n + out - 1) * c.kv_bytes
        dec = (out - 1) * (2 * (c.layer_params + c.head_params) + 4 * (n + out / 2) * c.d * c.layers)
    else:
        pre, kv = c.read_flops(n, all_logits=True), 0
        dec = sum(c.read_flops(n + i, all_logits=True) for i in range(1, int(out)))
    return {"prefill_tflop": pre / 1e12, "decode_tflop": dec / 1e12, "kv_mb": kv / 1e6}


def write_request_use(res: Path, tag: str, c: Cost) -> Path | None:
    """Every request of every study in one file: its times, tokens, operations and KV."""
    rows = []
    for path in sorted(res.glob(f"*_{tag}*_requests.csv")):
        for r in read(path):
            if r.get("prompt_tokens") is not None:
                rows.append({"file": path.name.removesuffix("_requests.csv"), **{k: r.get(k) for k in (
                    "group", "request", "prompt_tokens", "cached_tokens", "output_tokens", "queue_s", "prefill_s", "decode_s",
                    "ttft_s", "tpot_ms", "total_s")}, **request_use(c, r, cached=r["group"] != "m0")})
    if not rows:
        return None
    out = res / f"requests_{tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def add_steps(add, c: Cost, name: str, steps: list[dict]) -> None:
    """One engine's prefill and decode shares from its step log (nanoseconds)."""
    pre, dec = [s for s in steps if s["prefill_tokens"]], [s for s in steps if not s["prefill_tokens"]]
    seconds = lambda xs: sum(s["duration_ns"] for s in xs) / 1e9  # noqa: E731
    # A step's prompts are taken as equally long, which slightly undercounts attention.
    flops = sum(s["num_seqs"] * c.read_flops(s["prefill_tokens"] / s["num_seqs"]) for s in pre)
    add("S4", name, "prefill", c.prefill(flops, seconds(pre), len(pre), sum(s["prefill_tokens"] for s in pre)))
    tokens = sum(s["decode_tokens"] for s in dec)
    held = sum(s["kv_tokens_used"] for s in dec)  # cached tokens read, summed over steps
    add("S4", name, "decode", c.decode(tokens, len(dec), held / tokens, seconds(dec)))


def counters(path: Path, points: int = 60) -> dict | None:
    """One study's DCGM log (`dcgmi dmon -e 1002,1004,1005`, once per second): shares of time, 0-100, that the compute
    units, the matrix units and the memory interface were active, as the hardware counted them."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            if line.startswith("GPU"):
                rows.append([float(x) * 100 for x in line.split()[-3:]])
        except ValueError:  # N/A, or a half-written last line
            continue
    if not rows:
        return None
    size = -(-len(rows) // points)
    thin = [[sum(r[k] for r in rows[i:i + size]) / len(rows[i:i + size]) for k in range(3)] for i in range(0, len(rows), size)]
    active = sorted(r[2] for r in rows if r[0] > 50)  # seconds in which the GPU was working
    return {"seconds": [i * size for i in range(len(thin))], "sm": [t[0] for t in thin], "tensor": [t[1] for t in thin],
            "dram": [t[2] for t in thin], "dram_median": active[len(active) // 2] if active else None}


def engine_counters(path: Path, walls: list[float]) -> list[list[float]] | None:
    """The ladder's DCGM log cut into its engines: average compute, matrix and memory-interface activity (0-100) of each. Engines are
    the busy stretches between model loads; None unless there is one per run time in `walls`, of about that length."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            if line.startswith("GPU"):
                rows.append([float(x) * 100 for x in line.split()[-3:]])
        except ValueError:
            continue
    runs: list[list[int]] = []
    for i, r in enumerate(rows):
        if r[0] > 30:
            if runs and i - runs[-1][1] <= 3:
                runs[-1][1] = i
            else:
                runs.append([i, i])
    if len(runs) != len(walls) or any(abs(b - a + 1 - w) > max(3, 0.05 * w) for (a, b), w in zip(runs, walls)):
        return None
    return [[sum(r[k] for r in rows[a + 1:b]) / (b - a - 1) for k in range(3)] for a, b in runs]  # without the first and last, partly idle, second


POWER, HEAT = 0x4 | 0x80, 0x20 | 0x40  # NVML's reasons for a lowered clock: power cap or brake; software or hardware thermal limit


def log(path: Path, points: int = 60) -> dict | None:
    """One study's nvidia-smi log (written once per second by smoke_a.sh): averages, peaks and a thinned timeline."""
    if not path.exists():
        return None
    rows, clocks = [], []
    for line in path.read_text().splitlines():
        try:  # runs before 2026-12-23 have no clock, temperature and slowdown reasons
            _, busy, _, mem, watts, *more = line.split(", ")
            row = (float(busy), float(mem) / 1024, float(watts))
            clock = (float(more[0]), float(more[1]), int(more[2], 16)) if len(more) == 3 else None
            rows.append(row)
            clocks.append(clock)
        except ValueError:  # a header or a half-written last line
            continue
    if not rows:
        return None
    size = -(-len(rows) // points)
    thin = [[sum(r[k] for r in rows[i:i + size]) / len(rows[i:i + size]) for k in range(3)] for i in range(0, len(rows), size)]
    extra = {}
    if all(clocks):
        by = [clocks[i:i + size] for i in range(0, len(rows), size)]
        work = [c for r, c in zip(rows, clocks) if r[0] > 50] or clocks  # an idle GPU lowers its clock on purpose
        share = lambda bits: 100 * sum(bool(c[2] & bits) for c in work) / len(work)  # noqa: E731
        extra = {"clock": [sum(c[0] for c in b) / len(b) for b in by], "temperature": [sum(c[1] for c in b) / len(b) for b in by],
                 "clock_mean": sum(c[0] for c in work) / len(work), "clock_min": min(c[0] for c in work), "temperature_max": max(c[1] for c in work),
                 "power_capped": share(POWER), "too_hot": share(HEAT)}
    return {**extra, "seconds": [i * size for i in range(len(thin))], "busy": [t[0] for t in thin], "memory": [t[1] for t in thin],
            "power": [t[2] for t in thin], "busy_mean": sum(r[0] for r in rows) / len(rows),
            "memory_peak": max(r[1] for r in rows), "power_mean": sum(r[2] for r in rows) / len(rows)}


def write_clocks(run: Path, out: Path) -> list[dict]:
    """The GPU's clock, temperature and power limit in every test: a slower clock explains a slower repeat of the same work."""
    rows = []
    for path in sorted(run.glob("*.gpu.csv")):
        g = log(path)
        if g and "clock_mean" in g:
            rows.append({"test": path.name.removesuffix(".gpu.csv"), **{k: round(g[k], 1) for k in (
                "clock_mean", "clock_min", "temperature_max", "power_mean", "power_capped", "too_hot")}})
    if rows:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="GPU use per phase and study, from saved results")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--model", choices=sorted(SHAPES), required=True)
    p.add_argument("--gpu", choices=sorted(GPUS), required=True)
    args = p.parse_args()
    rows = phases(args.results, args.tag, Cost(args.model, args.gpu))
    pc = lambda v: "      –" if v is None else f"{v:7.1%}"  # noqa: E731
    for r in rows:
        print(f"{r['study']:<3} {r['case']:<36} {r['phase']:<8} compute {pc(r['compute'])}  memory bandwidth {pc(r['bandwidth'])}")
    out = args.results / f"gpu_use_{args.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    for r in write_clocks(next(iter(args.results.glob(f"smoke_a/*{args.model}")), args.results), args.results / f"gpu_clock_{args.tag}.csv"):
        print(f"{r['test']:<16} {r['clock_mean']:5.0f} MHz while working (lowest {r['clock_min']:.0f}), up to {r['temperature_max']:.0f} °C, "
              f"power limit {r['power_capped']:.0f}% of the time, heat limit {r['too_hot']:.0f}%")
    each = write_request_use(args.results, args.tag, Cost(args.model, args.gpu))
    print(f"wrote {each}" if each else "no per-request files with token counts")


if __name__ == "__main__":
    main()
