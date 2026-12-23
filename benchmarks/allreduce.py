"""How long GPUs take to add their partial results together: the cost tensor parallelism pays twice per layer (D1, N1).

One process per GPU, NCCL between them. Sizes are what the engine sends: one hidden state of `--hidden` 16-bit numbers
per token, for a decode step of 1 or 32 requests and for prompts of 512 and 2,048 tokens. `step_ms` is that all-reduce
times two per layer: the share of one engine step spent on it.

    python benchmarks/allreduce.py --gpus 2,4 --out results/allreduce.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, size: int, device: str, group: str, args, queue) -> None:
    cuda = device == "cuda"
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", init_method=group, rank=rank, world_size=size)
    for tokens in args.tokens:
        x = torch.ones(1, tokens, args.hidden, dtype=torch.bfloat16 if cuda else torch.float32, device=device)
        times = []
        for i in range(args.reps + 10):  # the first ten connect the GPUs and warm up
            x.fill_(1)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            if cuda:
                torch.cuda.synchronize()
            if i >= 10:
                times.append((time.perf_counter() - t0) * 1e3)
        assert x.eq(size).all(), "wrong sum"
        if rank == 0:
            mb = x.numel() * x.element_size() / 1e6
            ms = statistics.median(times)
            queue.put({"gpus": size, "tokens": tokens, "mb": round(mb, 3), "median_ms": ms, "p95_ms": sorted(times)[int(0.95 * len(times))],
                       "gb_s": mb / ms, "step_ms": 2 * args.layers * ms})
    dist.destroy_process_group()


def main() -> None:
    ints = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    p = argparse.ArgumentParser(description="All-reduce time between the GPUs of one machine")
    p.add_argument("--gpus", type=ints, default=[2, 4])
    p.add_argument("--tokens", type=ints, default=[1, 32, 512, 2048])
    p.add_argument("--hidden", type=int, default=4096, help="8B: 4096, 70B: 8192")
    p.add_argument("--layers", type=int, default=32, help="8B: 32, 70B: 80")
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = []
    for size in args.gpus:
        with tempfile.TemporaryDirectory() as d:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(worker, args=(size, args.device, f"file://{d}/group", args, queue), nprocs=size)
            rows += [queue.get() for _ in args.tokens]
    for r in rows:
        print(f"{r['gpus']} GPUs, {r['tokens']:>5} tokens ({r['mb']:7.2f} MB): {r['median_ms']:8.3f} ms, {r['gb_s']:6.2f} GB/s; "
              f"{2 * args.layers} per step = {r['step_ms']:.1f} ms")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
