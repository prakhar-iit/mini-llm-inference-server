"""S5 — KV pressure: contiguous slots (M4) vs a paged pool (M5), in-process (no server) to isolate the engine.

Two runs, each on its own milestone's code: `--layout contiguous` on M4 first, then the default `--layout paged` on M5,
which reads M4's results and writes both to the CSVs.

Part A, memory at a fixed KV budget: workload-B-shaped requests (100-token prompts, outputs uniform between
--out-min and --out-max), all queued at once.
  - Contiguous (M4) reserves max_model_len per request, so it runs budget ÷ (max_model_len × KV bytes/token)
    requests at a time, whatever their real length.
  - Paged (M5) holds ceil(tokens / 16) blocks per request. Measured: running requests per decode step, the
    share of held block slots that hold a real token (the rest is the half-filled last block), throughput.
Part B, pressure: the same requests with the pool shrunk step by step. Once a decode step finds no free block,
the newest request is preempted and later recomputed: preemptions, recomputed tokens, TTFT and inter-token
latency show the cliff.
Part C, kernels (M5b/M5c, GPU): decode step time at batch × context for the torch reference, FlashInfer and
flash-attn on the same pages, and M4's contiguous slots. Backends that aren't built yet are reported as skipped.

    PYTHONPATH=../minillm-m4/src python benchmarks/s5_kv_pressure.py --layout contiguous \\
        --model-dir models/Llama-3.1-8B --kv-gb 8 --gpu h100
    PYTHONPATH=../minillm-m5/src python benchmarks/s5_kv_pressure.py --model-dir models/Llama-3.1-8B --kv-gb 8 --gpu h100
    (smoke run: both commands with these sizes)
    python benchmarks/s5_kv_pressure.py --model-dir models/Llama-3.1-8B --kv-gb 0.25 --max-model-len 2048 \\
        --requests 32 --out-max 256 --fractions 1,0.5,0.25,0.125 --batches 1,8 --contexts 256,1024  # smoke run
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_check  # noqa: E402
import memory  # noqa: E402
import per_request  # noqa: E402
from s1_prefill_decode import GPUS, CostModel, sync  # noqa: E402

from minillm.attention import get_backend  # noqa: E402
from minillm.device import select_device  # noqa: E402
from minillm.engine.core import EngineCore  # noqa: E402
from minillm.engine.protocol import AddRequest  # noqa: E402
from minillm.model.loader import load_model  # noqa: E402

try:
    from minillm.cache.contiguous import KVCache  # noqa: E402
    from minillm.cache.paged import BLOCK_SIZE, PagedKVCache  # noqa: E402
except ModuleNotFoundError:  # M4: the caches lived in model/kv_cache.py, and there was no paged one
    from minillm.model.kv_cache import KVCache, SlotKVCache  # noqa: E402

    BLOCK_SIZE = 16

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p / 100 * len(xs)) - 1))]


def run(model, specs, max_model_len: int, max_seqs: int, num_blocks: int | None, group: str, requests: list[dict],
        held: dict) -> dict:
    """All requests queued at t=0, run to completion. Token times are taken as each step returns.
    Each request's own timings are appended to `requests`, memory by phase and every step to `held`."""
    paged = {} if num_blocks is None else {"num_kv_blocks": num_blocks}  # M4 reserves max_seqs slots instead
    core = EngineCore(model, max_model_len, step_log=True, max_batch_size=max_seqs,
                      max_num_batched_tokens=max(8192, max_model_len), **paged)
    for i, (prompt, n) in enumerate(specs):
        core.add_request(AddRequest(f"r{i}", prompt, n, ignore_eos=True))
    times: dict[str, list[int]] = {}
    first: dict[str, int] = {}
    mem, per_token = memory.Memory(model, next(model.parameters()).device), memory.kv_bytes_per_token(model)
    mem.start()
    t0 = time.perf_counter_ns()
    while core.has_work():
        out = core.step()
        now = time.perf_counter_ns()
        mem.core_step(core, per_token)
        for o in out.outputs:
            if o.new_token_ids:
                times.setdefault(o.req_id, []).append(now)
                first.setdefault(o.req_id, now - t0)
            if o.finished:
                t = o.timeline
                requests.append(per_request.row(group, t["queued"], t["scheduled"], t["first_token"], t["finished"],
                                                len(times[o.req_id]), request=int(o.req_id[1:]),
                                                prompt_tokens=len(specs[int(o.req_id[1:])][0]), cached_tokens=0))
    wall = (time.perf_counter_ns() - t0) / 1e9
    held.setdefault("memory", []).extend(mem.rows(group))
    held.setdefault("steps", []).extend(mem.step_rows(group))
    if paged:
        core.check_blocks()  # R3 after every run
    log = core.step_log
    decode = [r for r in log if r.prefill_tokens == 0]
    itl = [(b - a) / 1e9 for ts in times.values() for a, b in zip(ts, ts[1:])]
    out_tokens = sum(n for _, n in specs)
    prompt_tokens = sum(len(p) for p, _ in specs)
    held = [r.kv_tokens_used / (r.kv_blocks_used * BLOCK_SIZE) for r in decode if r.kv_blocks_used] if paged else []
    return {
        "max_seqs": max_seqs, "num_blocks": num_blocks, "wall_s": wall, "output_tok_s": out_tokens / wall,
        "mean_running": statistics.fmean(r.num_seqs for r in decode), "max_running": max(r.num_seqs for r in decode),
        "block_fill": statistics.fmean(held) if held else None,
        "peak_blocks_used": max(r.kv_blocks_used for r in log) if paged else None,
        "preemptions": sum(r.num_preempted for r in log) if paged else 0,
        "recomputed_tokens": sum(r.prefill_tokens for r in log) - prompt_tokens,
        "ttft_p50_s": pct(list(first.values()), 50) / 1e9, "ttft_p99_s": pct(list(first.values()), 99) / 1e9,
        "prefill_s": sum(r.duration_ns for r in log if r.prefill_tokens) / 1e9,
        "decode_s": sum(r.duration_ns for r in decode) / 1e9, "decode_steps": len(decode),
        "prefill_steps": len(log) - len(decode),
        "itl_p50_ms": pct(itl, 50) * 1e3, "itl_p99_ms": pct(itl, 99) * 1e3, "itl_max_ms": max(itl) * 1e3,
    }


@torch.inference_mode()
def decode_step_paged(model, batch: int, ctx: int, steps: int, device) -> float:
    """Median decode step (s) with `batch` sequences of `ctx` cached tokens each, through the model's backend."""
    core = EngineCore(model, ctx + steps + 1, max_batch_size=batch, step_log=True,
                      num_kv_blocks=batch * -(-(ctx + steps + 1) // BLOCK_SIZE), max_num_batched_tokens=batch * ctx)
    for i in range(batch):
        core.add_request(AddRequest(f"k{i}", [random.randrange(3, 1000) for _ in range(ctx)], steps + 1,
                                    ignore_eos=True))
    while core.has_work():
        core.step()
    d = [r.duration_ns / 1e9 for r in core.step_log if r.prefill_tokens == 0]
    return statistics.median(d[2:] if len(d) > 4 else d)


@torch.inference_mode()
def decode_step_contiguous(model, batch: int, ctx: int, steps: int, device) -> float:
    """The same through M4's slots: one contiguous [batch, Hkv, max_len, Dh] buffer per layer."""
    p = next(model.parameters())
    cache = SlotKVCache(model.config, batch, ctx + steps + 1, device, p.dtype)
    ids = torch.randint(3, 1000, (batch, ctx), device=device)
    nxt = model(ids, kv_cache=cache.batch(0, batch, [ctx] * batch), last_only=True)[:, -1].argmax(-1, keepdim=True)
    times = []
    for _ in range(steps):
        sync(device)
        t0 = time.perf_counter()
        nxt = model(nxt, kv_cache=cache.batch(0, batch, [1] * batch), last_only=True)[:, -1].argmax(-1, keepdim=True)
        sync(device)
        times.append(time.perf_counter() - t0)
    return statistics.median(times[2:] if len(times) > 4 else times)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(pressure: list[dict], prompt_len: int, path: Path) -> None:
    """Part B's charts; also redraws them from the saved CSV."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from charts import finish
    except ImportError:
        return
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(21, 4.2))
    pressure = sorted(pressure, key=lambda r: r["fraction"])
    names = [f"{r['fraction'] * 100:.3g}%" for r in pressure]
    decode = [r["decode_s"] for r in pressure]
    d.bar(names, decode, label="generating (decode)")
    d.bar(names, [r["prefill_s"] for r in pressure], bottom=decode, label="reading prompts (prefill), redone work included")
    d.set(xlabel="KV memory (share of the full amount)", ylabel="Total time (seconds)", title="Where the time goes")
    d.legend()
    fr = [r["fraction"] for r in pressure]
    a.plot(fr, [r["output_tok_s"] for r in pressure], marker="o")
    a.set(xscale="log", xlabel="KV memory (share of the full amount)", ylabel="Total speed (tokens per second)", title="Speed as memory shrinks")
    b.plot(fr, [r["preemptions"] for r in pressure], marker="o", label="times a request was paused")
    b.plot(fr, [r["recomputed_tokens"] / max(1, prompt_len) for r in pressure], marker="s",
           label="work redone (in prompts' worth)")
    b.set(xscale="log", xlabel="KV memory (share of the full amount)", ylabel="Count", title="Requests paused and restarted")
    b.legend()
    c.plot(fr, [r["ttft_p99_s"] * 1e3 for r in pressure], marker="o", label="time to first token, slowest 1%")
    c.plot(fr, [r["itl_p99_ms"] for r in pressure], marker="s", label="pause between tokens, slowest 1%")
    c.set(xscale="log", yscale="log", xlabel="KV memory (share of the full amount)", ylabel="Time (ms)", title="Delays as memory shrinks")
    c.legend()
    for ax in (a, b, c):
        ax.set_xticks(fr, names)
        ax.set_xticks([], minor=True)
    finish(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="S5: KV pressure, contiguous vs paged")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--gpu", choices=sorted(GPUS), help="for the bandwidth line in part C")
    ap.add_argument("--kv-gb", type=float, default=8.0, help="part A's KV budget")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--requests", type=int, default=256)
    ap.add_argument("--prompt-len", type=int, default=100)
    ap.add_argument("--out-min", type=int, default=16)
    ap.add_argument("--out-max", type=int, default=1000)
    ap.add_argument("--max-seqs", type=int, default=256, help="paged: cap on running requests")
    ap.add_argument("--fractions", default="1,0.5,0.25,0.125,0.0625", help="part B: pool sizes, share of part A's")
    ap.add_argument("--backends", default="torch_ref,flashinfer,flash_attn")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--contexts", default="512,4096")
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--skip", default="", help="comma-separated parts to skip: a,b,c, or m4 for M4's half")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--layout", default="paged", choices=["contiguous", "paged"], help="contiguous: M4's half, run first")
    ap.add_argument("--any-engine", action="store_true", help="skip the check that minillm is this study's milestone")
    args = ap.parse_args()

    info = select_device(args.device)
    model = load_model(args.model_dir, info.device, info.dtype)
    cfg = model.config
    tag = args.tag or f"{args.model_dir.name}_{args.gpu or info.device.type}"
    RESULTS.mkdir(exist_ok=True)
    skip = set(args.skip.split(","))
    bpt = KVCache.bytes_per_token(cfg, info.dtype)
    budget = int(args.kv_gb * 2**30)
    on_m4 = args.layout == "contiguous"
    if not args.any_engine:
        engine_check.require("S5", "m4" if on_m4 else "m5", tag)
    blocks = None if on_m4 else PagedKVCache.blocks_for_bytes(cfg, info.dtype, budget)
    setup = {k: str(getattr(args, k)) for k in ("model_dir", "kv_gb", "max_model_len", "requests", "prompt_len", "out_min",
                                                "out_max", "batches", "contexts", "decode_steps", "seed")}
    m4_file = RESULTS / f"s5_{tag}_m4.json"
    m4 = {}
    if not on_m4 and not {"a", "c"} <= skip and "m4" not in skip:
        if not m4_file.exists():
            raise SystemExit(f"{m4_file} is missing: run --layout contiguous on M4 first (or --skip m4)")
        m4 = json.loads(m4_file.read_text())
        if m4["setup"] != setup:
            raise SystemExit(f"{m4_file} was measured with different settings: {m4['setup']}")
    rng = random.Random(args.seed)
    specs = [([rng.randrange(3, cfg.vocab_size) for _ in range(args.prompt_len)], rng.randint(args.out_min, args.out_max))
             for _ in range(args.requests)]
    random.seed(args.seed)
    held: dict = m4.get("held", {})

    if "a" not in skip:
        slots = budget // (args.max_model_len * bpt)
        mean_len = args.prompt_len + (args.out_min + args.out_max) / 2
        print(f"S5 part A on {info.name}: {args.kv_gb} GiB of KV = {budget // bpt} tokens ({bpt // 1024} KB/token)")
        print(f"  contiguous: {slots} slots of {args.max_model_len} tokens; a request averages ~{mean_len:.0f} tokens, "
              f"so ~{mean_len / args.max_model_len:.1%} of the reservation holds real tokens")
        if slots < 1:
            raise SystemExit("budget too small for one contiguous slot: raise --kv-gb or lower --max-model-len")
        rows, requests = ([m4["memory"]], m4["requests"]) if m4 else ([], [])
        rows.append({"mode": args.layout, **run(model, specs, args.max_model_len, slots if on_m4 else args.max_seqs, blocks,
                                                args.layout, requests, held)})
        for r in rows:
            print(f"  {r['mode']:<22} running mean {r['mean_running']:6.1f} max {r['max_running']:4d}  "
                  f"{r['output_tok_s']:8.1f} tok/s  preemptions {r['preemptions']}"
                  + f"  prefill {r['prefill_s']:.1f} s  decode {r['decode_s']:.1f} s"
                  + (f"  block fill {r['block_fill']:.1%}" if r["block_fill"] else ""))
        if on_m4:
            m4 = {"memory": rows[0], "requests": requests, "held": held}
        else:
            if len(rows) == 2:
                print(f"  paged / contiguous throughput: {rows[1]['output_tok_s'] / rows[0]['output_tok_s']:.2f}×")
            write_csv(RESULTS / f"s5_{tag}_memory.csv", rows)
            per_request.write(RESULTS / f"s5_{tag}_memory_requests.csv", requests)

    pressure, requests = [], []
    if "b" not in skip and not on_m4:
        print(f"S5 part B: shrink the pool ({args.requests} requests, cap {args.max_seqs} running)")
        need = -(-(args.prompt_len + args.out_max) // BLOCK_SIZE)
        for frac in (float(x) for x in args.fractions.split(",")):
            n = max(need, int(blocks * frac))
            r = {"fraction": frac, **run(model, specs, args.max_model_len, args.max_seqs, n, str(frac), requests, held)}
            pressure.append(r)
            print(f"  pool {frac:6.3f} ({n:6d} blocks)  running mean {r['mean_running']:6.1f}  "
                  f"preemptions {r['preemptions']:5d}  recomputed {r['recomputed_tokens']:7d} tok  "
                  f"{r['output_tok_s']:8.1f} tok/s  TTFT p99 {r['ttft_p99_s']:7.2f} s  ITL p99 {r['itl_p99_ms']:7.1f} "
                  f"max {r['itl_max_ms']:7.1f} ms  prefill {r['prefill_s']:.1f} s  decode {r['decode_s']:.1f} s")
        write_csv(RESULTS / f"s5_{tag}_pressure.csv", pressure)
        per_request.write(RESULTS / f"s5_{tag}_pressure_requests.csv", requests)

    if held and not on_m4:
        memory.write(RESULTS / f"s5_{tag}_gpu_memory.csv", held["memory"])
        memory.write(RESULTS / f"s5_{tag}_steps.csv", held["steps"], memory.STEP_FIELDS)

    kernels = [] if on_m4 else m4.get("kernels", [])
    if "c" not in skip:
        print("S5 part C: decode step time by backend (ms)")
        cost = CostModel(model)
        layers = [layer.self_attn for layer in model.model.layers]
        original = layers[0].backend
        for name in ["contiguous"] if on_m4 else args.backends.split(","):
            for b in (int(x) for x in args.batches.split(",")):
                for ctx in (int(x) for x in args.contexts.split(",")):
                    try:
                        if name == "contiguous":
                            step = decode_step_contiguous(model, b, ctx, args.decode_steps, info.device)
                        else:
                            backend = get_backend(name)
                            for a in layers:
                                a.backend = backend
                            step = decode_step_paged(model, b, ctx, args.decode_steps, info.device)
                    except (NotImplementedError, RuntimeError, ValueError, ImportError) as e:
                        print(f"  {name:<12} skipped: {e}")
                        break
                    finally:
                        for a in layers:
                            a.backend = original
                    bytes_read = cost.weight_bytes + b * ctx * cost.kv_bytes_per_token
                    mbu = bytes_read / step / GPUS[args.gpu][1] if args.gpu else None
                    kernels.append({"backend": name, "batch": b, "context": ctx, "step_ms": step * 1e3, "mbu": mbu})
                    print(f"  {name:<12} B={b:<3} ctx={ctx:<6} {step * 1e3:8.2f} ms"
                          + (f"  MBU {mbu:5.1%}" if mbu else ""))
                else:
                    continue
                break
        if kernels and not on_m4:
            write_csv(RESULTS / f"s5_{tag}_kernels.csv", kernels)

    if on_m4:
        m4_file.write_text(json.dumps({"setup": setup, **m4, "kernels": kernels}))
        print(f"  saved {m4_file.name}; now run --layout paged on M5")
    if pressure:
        plot(pressure, args.prompt_len, RESULTS / f"s5_{tag}.png")


if __name__ == "__main__":
    main()
