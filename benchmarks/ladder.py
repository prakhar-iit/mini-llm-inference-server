"""The optimization ladder: the same requests through every engine, m0 to m6, on one GPU.

Each study S0-S6 isolates one optimization with its own workload, so their gains can't be multiplied. This script
answers the other question: on ONE workload, how much does each milestone add over the one before?

- Every engine runs from its own git tag, in its own process (worktrees ../minillm-m0 ... are created if missing).
- Same requests in the same order, all queued at t=0: a shared prefix (what M6 reuses) + a real UltraChat prompt,
  and output lengths that vary (what M4 needs to win). Output lengths are fixed per request; EOS is ignored.
- Same KV memory for the batching engines (--kv-gb). M3 and M4 reserve --max-model-len per slot, so the budget sets
  their batch size; M5 and M6 hand out blocks, so the budget sets how many tokens fit.
- m6fi is m6 with the FlashInfer kernel.

    python benchmarks/ladder.py --model-dir models/Llama-3.1-8B --tag 8b
Writes results/ladder_<tag>.csv, .png and _workload.json, plus _requests.csv (every request), _steps.csv (every engine step:
time, tokens, KV, peak memory) and _memory.csv (peaks by phase).

--prompt-len N gives every request a random prompt of exactly N tokens, half of it shared: one run per length shows how
each engine's phases and memory change with text length.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import engine_check
import memory
import per_request
from memory import kv_bytes_per_token

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
ADDS = {"m0": "no KV cache", "m1": "+ KV cache", "m2": "+ server engine", "m3": "+ static batching",
        "m4": "+ continuous batching", "m5": "+ paged KV", "m6": "+ prefix cache", "m6fi": "+ FlashInfer"}


# ---------- child: one engine ----------


class Timed:
    """Wraps the model so greedy_generate's steps can be timed: each loop reads the token back before the next call."""

    def __init__(self, model, mem, kv_per_token: int):
        self.model, self.calls, self.mem, self.kv_per_token = model, [], mem, kv_per_token

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, *a, **kw):
        self.calls.append(time.monotonic_ns())
        out = self.model(*a, **kw)
        first = len(self.calls) == 1
        self.held = a[0].shape[1] if first else self.held + 1  # tokens of text so far; also in the KV cache, when there is one
        self.mem.stop("prefill" if first else "decode", self.held * self.kv_per_token, step=len(self.mem.steps), ms=None, requests=1,
                      prefill_tokens=self.held if first else 0, decode_tokens=int(not first), text_tokens=self.held)
        return out


def run_loop(model, reqs, generate, device, cached: bool) -> dict:
    import torch

    mem = memory.Memory(model, device)
    timed, rows, prefill, decode = Timed(model, mem, kv_bytes_per_token(model) if cached else 0), [], 0, 0
    generate(model, torch.tensor([reqs[0]["prompt"][:32]], device=device), 4)  # warm-up
    mem.start()
    t0 = time.monotonic_ns()
    for r in reqs:
        timed.calls.clear()
        before = len(mem.steps)
        out = generate(timed, torch.tensor([r["prompt"]], device=device), r["output"])
        end = time.monotonic_ns()
        assert len(out) == r["output"]
        start, first = timed.calls[0], timed.calls[1]
        prefill, decode = prefill + first - start, decode + end - first
        rows.append((start - t0, first - t0, end - t0, r["output"]))
        for s, a, b in zip(mem.steps[before:], timed.calls, [*timed.calls[1:], end]):
            s["ms"] = (b - a) / 1e6  # until the next call, so reading the token back is included
    return {"wall_s": rows[-1][2] / 1e9, "prefill_s": prefill / 1e9, "decode_s": decode / 1e9, "running": 1.0,
            "rows": rows, "preemptions": 0, "decode_steps": sum(r["output"] - 1 for r in reqs), "prefill_steps": len(reqs), "cached_tokens": 0,
            "ids": [(i, len(r["prompt"]), 0) for i, r in enumerate(reqs)], "memory": mem.rows(""), "steps": mem.steps}


def run_core(model, reqs, tag: str, args) -> dict:
    from minillm.engine.core import EngineCore
    from minillm.engine.protocol import AddRequest

    kw = {}
    per_token = kv_bytes_per_token(model)
    budget = int(args.kv_gb * 2**30)
    if tag in ("m3", "m4"):
        kw["max_batch_size"] = max(1, budget // (per_token * args.max_model_len))
    elif tag != "m2":
        from minillm.cache.paged import BLOCK_SIZE

        kw.update(max_batch_size=len(reqs), num_kv_blocks=budget // (per_token * BLOCK_SIZE))
    core = EngineCore(model, args.max_model_len, step_log=True, **kw)
    core.add_request(AddRequest("warmup", [7] * 32, 4, ignore_eos=True))
    while core.has_work():
        core.step()
    core.step_log.clear()
    mem = memory.Memory(model, next(model.parameters()).device)
    mem.start()
    t0 = time.monotonic_ns()
    for i, r in enumerate(reqs):
        core.add_request(AddRequest(str(i), r["prompt"], r["output"], ignore_eos=True))
    rows, ids = [], []
    while core.has_work():
        out = core.step()
        mem.core_step(core, per_token)
        for o in out.outputs:
            if o.finished:
                t = o.timeline
                assert o.num_output_tokens == reqs[int(o.req_id)]["output"], o
                rows.append((t["scheduled"] - t0, t["first_token"] - t0, t["finished"] - t0, o.num_output_tokens))
                ids.append((int(o.req_id), len(reqs[int(o.req_id)]["prompt"]), getattr(o, "num_cached_tokens", 0)))
    wall = (time.monotonic_ns() - t0) / 1e9
    assert len(rows) == len(reqs)
    log = core.step_log
    dec = [r for r in log if not r.prefill_tokens]
    return {"wall_s": wall, "prefill_s": sum(r.duration_ns for r in log if r.prefill_tokens) / 1e9,
            "decode_s": sum(r.duration_ns for r in dec) / 1e9, "running": statistics.fmean(r.num_seqs for r in dec),
            "rows": rows, "preemptions": sum(getattr(r, "num_preempted", 0) for r in log), "decode_steps": len(dec),
            "prefill_steps": len(log) - len(dec), "cached_tokens": max(0, sum(len(r["prompt"]) for r in reqs) - sum(r.prefill_tokens for r in log)),
            "ids": ids, "memory": mem.rows(""), "steps": mem.steps}


def child(args) -> None:
    engine = engine_check.verify(args.child[:2])  # stops if this process imported another version
    from minillm import generate
    from minillm.device import select_device
    from minillm.model.loader import load_model

    reqs = json.loads(Path(args.workload).read_text())
    info, kw = select_device(args.device), {}
    if args.child == "m6fi":
        from minillm.attention import get_backend

        kw["backend"] = get_backend("flashinfer")
    model = load_model(args.model_dir, info.device, info.dtype, **kw)
    if args.child in ("m0", "m1"):
        fn = generate.greedy_generate_no_cache if args.child == "m0" else generate.greedy_generate
        res = run_loop(model, reqs, fn, info.device, cached=args.child == "m1")
    else:
        res = run_core(model, reqs, args.child, args)
    res["device"] = info.name
    res["engine_check"] = engine
    Path(args.out).write_text(json.dumps(res))


# ---------- parent ----------


def make_workload(args) -> list[dict]:
    rng = random.Random(args.seed)
    if args.prompt_len:
        from transformers import AutoConfig

        vocab = args.vocab_size or AutoConfig.from_pretrained(args.model_dir).vocab_size
        half = args.prompt_len // 2
        shared = [rng.randrange(3, vocab) for _ in range(half)]
        users = [[rng.randrange(3, vocab) for _ in range(args.prompt_len - half)] for _ in range(args.requests)]
    elif args.vocab_size:
        shared = [rng.randrange(3, args.vocab_size) for _ in range(args.shared)]
        users = [[rng.randrange(3, args.vocab_size) for _ in range(rng.randint(40, 250))] for _ in range(args.requests)]
    else:
        from transformers import AutoTokenizer

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from workloads import workload_a, workload_b

        tok = AutoTokenizer.from_pretrained(args.model_dir)
        shared = workload_a(tok, 1, args.shared)[0].prompt_token_ids
        users = [s.prompt_token_ids[1:] for s in workload_b(tok, args.requests)]  # drop the second BOS
    return [{"prompt": shared + u, "output": rng.randint(args.out_min, args.out_max)} for u in users]


def summarize(engine: str, r: dict) -> dict:
    ms = 1e-6
    ttft = [first * ms for _, first, _, _ in r["rows"]]  # every request is queued at t=0
    tpot = [(end - first) * ms / (n - 1) for _, first, end, n in r["rows"]]
    tokens = sum(n for *_, n in r["rows"])
    return {"engine": engine, "adds": ADDS[engine], "tok_s": tokens / r["wall_s"], "wall_s": r["wall_s"],
            "prefill_s": r["prefill_s"], "decode_s": r["decode_s"], "mean_running": r["running"],
            "ttft_mean_ms": statistics.fmean(ttft), "ttft_max_ms": max(ttft),
            "tpot_mean_ms": statistics.fmean(tpot), "preemptions": r["preemptions"], "output_tokens": tokens,
            "decode_steps": r["decode_steps"], "prefill_steps": r["prefill_steps"], "cached_tokens": r["cached_tokens"]}


def plot(rows: list[dict], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from charts import finish
    from names import axis

    names = [axis(r['engine']) for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(17, 9))
    a, b, c, d = axes.flat
    a.bar_label(a.bar(names, [r["tok_s"] for r in rows], color="tab:blue"),
                labels=[f"{r['tok_s']:.0f}\n({r['tok_s'] / rows[0]['tok_s']:.1f}×)" for r in rows])
    a.set(ylabel="Output throughput (tokens per second)", title="Output throughput (and gain over the naive engine)")
    a.margins(y=0.18)
    b.bar(names, [r["prefill_s"] for r in rows], label="reading prompts (prefill)")
    b.bar(names, [r["decode_s"] for r in rows], bottom=[r["prefill_s"] for r in rows], label="generating (decode)")
    b.set(ylabel="Total time (seconds)", title="Where the time goes", yscale="linear")
    b.legend()
    c.bar_label(c.bar(names, [r["ttft_mean_ms"] / 1e3 for r in rows], color="tab:green"), fmt="%.1f")
    c.set(ylabel="Average time to first token (seconds)", title="Wait for the first token, when all requests arrive at once")
    d.bar_label(d.bar(names, [r["tpot_mean_ms"] for r in rows], color="tab:red"), fmt="%.0f")
    d.set(ylabel="Average time per token (ms)", title="Speed one user sees after the first token")
    for ax in axes.flat:
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle(title)
    finish(fig, path)


def main() -> None:
    p = argparse.ArgumentParser(description="The same requests through every engine, m0 to m6")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--engines", default=",".join(ADDS))
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--shared", type=int, default=512, help="tokens every prompt starts with")
    p.add_argument("--prompt-len", type=int, help="every prompt random and exactly this long, half of it shared")
    p.add_argument("--out-min", type=int, default=16)
    p.add_argument("--out-max", type=int, default=96)
    p.add_argument("--kv-gb", type=float, default=2.0, help="KV memory for m3 and later")
    p.add_argument("--max-model-len", type=int, default=2048, help="longest request the server must accept")
    p.add_argument("--vocab-size", type=int, help="random prompts instead of UltraChat (tiny test models)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="run")
    p.add_argument("--child", help=argparse.SUPPRESS)
    p.add_argument("--workload", help=argparse.SUPPRESS)
    p.add_argument("--out", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        return child(args)

    RESULTS.mkdir(exist_ok=True)
    reqs = make_workload(args)
    workload = RESULTS / f"ladder_{args.tag}_workload.json"
    workload.write_text(json.dumps(reqs))
    print(f"ladder: {len(reqs)} requests, {sum(len(r['prompt']) for r in reqs)} prompt tokens ({len(os.path.commonprefix([r['prompt'] for r in reqs]))} shared by "
          f"all), {sum(r['output'] for r in reqs)} output tokens, {args.kv_gb} GiB of KV", flush=True)
    rows, requests, mem, steps, device = [], [], [], [], ""
    for engine in args.engines.split(","):
        tree = REPO.parent / f"minillm-{engine[:2]}"
        if not tree.exists():
            subprocess.run(["git", "worktree", "add", str(tree), engine[:2]], cwd=REPO, check=True, capture_output=True)
        out = RESULTS / f"ladder_{args.tag}_{engine}.json"
        out.unlink(missing_ok=True)
        subprocess.run([sys.executable, __file__, "--model-dir", args.model_dir, "--device", args.device, "--kv-gb",
                        str(args.kv_gb), "--max-model-len", str(args.max_model_len), "--child", engine, "--workload",
                        str(workload), "--out", str(out)], check=True, env={**os.environ, "PYTHONPATH": str(tree / "src")})
        res = json.loads(out.read_text())
        out.unlink()
        device = res["device"]
        engine_check.record("M0–M6", res["engine_check"], args.tag)
        r = summarize(engine, res)
        rows.append(r)
        requests += [per_request.row(engine, 0, *x, request=i, prompt_tokens=n, cached_tokens=c)  # every request is queued at t=0
                     for x, (i, n, c) in zip(res["rows"], res["ids"], strict=True)]
        per_request.write(RESULTS / f"ladder_{args.tag}_requests.csv", requests)
        mem += [{**x, "group": engine} for x in res["memory"]]
        memory.write(RESULTS / f"ladder_{args.tag}_memory.csv", mem)
        steps += [{"group": engine, **x} for x in res["steps"]]
        memory.write(RESULTS / f"ladder_{args.tag}_steps.csv", steps, memory.STEP_FIELDS)
        prev = f"  {r['tok_s'] / rows[-2]['tok_s']:5.2f}× {rows[-2]['engine']}" if len(rows) > 1 else ""
        print(f"  {engine:<5}{ADDS[engine]:<22}{r['tok_s']:8.1f} tok/s  {r['wall_s']:7.1f} s (prefill {r['prefill_s']:6.1f}, "
              f"decode {r['decode_s']:6.1f})  TTFT mean {r['ttft_mean_ms'] / 1e3:6.1f} s  TPOT {r['tpot_mean_ms']:6.1f} ms  "
              f"running {r['mean_running']:5.1f}  preempted {r['preemptions']}{prev}", flush=True)
        with open(RESULTS / f"ladder_{args.tag}.csv", "w", newline="") as fh:  # after every engine: keep partial runs
            w = csv.DictWriter(fh, fieldnames=list(r))
            w.writeheader()
            w.writerows(rows)
    plot(rows, f"Same {len(reqs)} requests through every engine — {Path(args.model_dir).name}, {device}",
         RESULTS / f"ladder_{args.tag}.png")


if __name__ == "__main__":
    main()
