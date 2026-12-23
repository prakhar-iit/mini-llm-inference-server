"""S1 — prefill vs decode.

With a KV cache, a request has two phases with different bottlenecks:
- prefill: one pass over the whole prompt -> time to first token (TTFT). Many tokens per weight read,
  so it should be compute-bound (judge by MFU).
- decode: one token per step -> inter-token latency (ITL). Every step re-reads all weights for a
  single token, so it should be memory-bandwidth-bound (judge by MBU).

Two sweeps, batch 1, random token ids:
  A. prompt length 128 -> 16K, 16 output tokens: TTFT and prefill MFU vs prompt length.
  B. 128-token prompt, 2,000 output tokens: ITL and decode MBU vs context length.

Writes results/s1_<tag>.csv and .png. Pass --gpu for MFU/MBU (needs the GPU's peak numbers); on the
smoke run (tiny config, or the 8B on the L4) the run only checks shapes, and its numbers never go in a write-up.

    PYTHONPATH=../minillm-m1/src python benchmarks/s1_prefill_decode.py --model-dir models/Llama-3.1-8B --gpu l4
    PYTHONPATH=../minillm-m1/src python benchmarks/s1_prefill_decode.py --model-dir models/Llama-3.1-8B --prompt-lengths 128,512,2048 --decode-tokens 300
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

import engine_check
import memory
import per_request
from gpu_use import GPUS
from minillm.device import select_device
from minillm.model.loader import load_model

try:
    from minillm.cache.contiguous import KVCache
except ModuleNotFoundError:  # S3 imports this file on M3's engine, where the caches lived in model/kv_cache.py
    from minillm.model.kv_cache import KVCache

REPO = Path(__file__).resolve().parent.parent

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class CostModel:
    """FLOPs and bytes per step from the plan's formulas (matmuls and attention; norms etc. ignored)."""

    def __init__(self, model) -> None:
        c = model.config
        self.layers, self.d = c.num_hidden_layers, c.hidden_size
        # Weights touched by matmuls: every Linear in the decoder layers, plus lm_head (V × D).
        self.layer_params = sum(p.numel() for n, p in model.model.layers.named_parameters() if p.dim() == 2)
        self.head_params = c.vocab_size * c.hidden_size
        p = next(model.parameters())
        self.weight_bytes = (self.layer_params + self.head_params) * p.element_size()
        self.kv_bytes_per_token = KVCache.bytes_per_token(c, p.dtype)

    def prefill_flops(self, n: int) -> float:
        # 2 FLOPs per weight per token; lm_head runs on the last position only (last_only);
        # attention ≈ 2·n²·d·L.
        return 2 * self.layer_params * n + 2 * self.head_params + 2 * n * n * self.d * self.layers

    def decode_bytes(self, ctx: int) -> float:
        # Every decode step reads all weights once, plus the cached K/V of every earlier token.
        return self.weight_bytes + ctx * self.kv_bytes_per_token


@torch.inference_mode()
def timed_generation(model, prompt_len: int, new_tokens: int, device: torch.device) -> tuple[float, list[float]]:
    """Greedy generation from a random prompt. Returns (TTFT seconds, seconds per decode step)."""
    p = next(model.parameters())
    cache = KVCache(model.config, 1, prompt_len + new_tokens, device, p.dtype)
    ids = torch.randint(0, model.config.vocab_size, (1, prompt_len), device=device)

    sync(device)
    t0 = time.perf_counter()
    logits = model(ids, kv_cache=cache, last_only=True)
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    sync(device)
    ttft = time.perf_counter() - t0

    steps = []
    for _ in range(new_tokens - 1):
        t0 = time.perf_counter()
        logits = model(nxt, kv_cache=cache, last_only=True)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        sync(device)
        steps.append(time.perf_counter() - t0)
    return ttft, steps


@torch.inference_mode()
def memory_use(model, prompt_len: int, new_tokens: int, device: torch.device) -> list[dict]:
    """Peak GPU memory of the prefill and of the decode steps after it. Not timed."""
    p = next(model.parameters())
    per_token = KVCache.bytes_per_token(model.config, p.dtype)
    ids = torch.randint(0, model.config.vocab_size, (1, prompt_len), device=device)
    mem = memory.Memory(model, device)
    mem.start()
    cache = KVCache(model.config, 1, prompt_len + new_tokens, device, p.dtype)
    nxt = model(ids, kv_cache=cache, last_only=True)[:, -1].argmax(-1, keepdim=True)
    mem.stop("prefill", prompt_len * per_token)
    for i in range(new_tokens - 1):
        nxt = model(nxt, kv_cache=cache, last_only=True)[:, -1].argmax(-1, keepdim=True)
        mem.stop("decode", (prompt_len + i + 1) * per_token)
    return mem.rows(prompt_len)


def main() -> None:
    parser = argparse.ArgumentParser(description="S1: prefill vs decode with a KV cache")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--gpu", choices=sorted(GPUS), help="peak numbers for MFU/MBU")
    parser.add_argument("--prompt-lengths", default="128,256,512,1024,2048,4096,8192,16384")
    parser.add_argument("--prefill-reps", type=int, default=3)
    parser.add_argument("--decode-prompt", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=2000)
    parser.add_argument("--tag", default=None, help="output name suffix (default: model + device)")
    parser.add_argument("--any-engine", action="store_true", help="skip the check that minillm is this study's milestone")
    args = parser.parse_args()

    info = select_device(args.device)
    model = load_model(args.model_dir, info.device, info.dtype)
    cost = CostModel(model)
    peak_flops, peak_bw = GPUS[args.gpu] if args.gpu else (None, None)
    tag = args.tag or f"{args.model_dir.name}_{args.gpu or info.device.type}"
    if not args.any_engine:
        engine_check.require("S1", "m1", tag)
    print(f"S1 on {info.name} ({info.device}, {info.dtype}), model={args.model_dir.name}")
    print(f"  weights read per decode step: {cost.weight_bytes / 1e9:.2f} GB; "
          f"KV cache: {cost.kv_bytes_per_token / 1024:.0f} KB/token")
    if peak_bw:
        print(f"  decode floor (weights / bandwidth): {cost.weight_bytes / peak_bw * 1e3:.2f} ms")

    timed_generation(model, 64, 4, info.device)  # warm-up

    rows, reps, mem = [], [], []
    print("Sweep A: prefill")
    for n in (int(x) for x in args.prompt_lengths.split(",")):
        ttfts, itls = [], []
        for _ in range(args.prefill_reps):
            ttft, steps = timed_generation(model, n, 16, info.device)
            ttfts.append(ttft)
            itls.extend(steps)
        ttft, itl = statistics.median(ttfts), statistics.median(itls)
        reps += [{"group": n, "phase": ph, "ms": t * 1e3} for ph, ts in (("prefill", ttfts), ("decode", itls)) for t in ts]
        mem += memory_use(model, n, 16, info.device)
        tflops = cost.prefill_flops(n) / ttft / 1e12
        mfu = tflops * 1e12 / peak_flops if peak_flops else None
        rows.append({"sweep": "prefill", "tokens": n, "ttft_ms": ttft * 1e3, "itl_ms": itl * 1e3,
                     "achieved_tflops": tflops, "mfu": mfu, "achieved_gbps": None, "mbu": None})
        print(f"  prompt={n:>6}  TTFT={ttft * 1e3:9.1f} ms  ITL={itl * 1e3:7.2f} ms  "
              f"{tflops:6.2f} TFLOP/s" + (f"  MFU={mfu:5.1%}" if mfu is not None else ""))

    print("Sweep B: decode")
    _, steps = timed_generation(model, args.decode_prompt, args.decode_tokens, info.device)
    for i, sec in enumerate(steps):
        ctx = args.decode_prompt + 1 + i  # tokens already in the cache when this step runs
        gbps = cost.decode_bytes(ctx) / sec / 1e9
        rows.append({"sweep": "decode", "tokens": ctx, "ttft_ms": None, "itl_ms": sec * 1e3,
                     "achieved_tflops": None, "mfu": None, "achieved_gbps": gbps,
                     "mbu": gbps * 1e9 / peak_bw if peak_bw else None})
    for ctx_row in rows[-len(steps)::max(1, len(steps) // 6)]:
        print(f"  context={ctx_row['tokens']:>6}  ITL={ctx_row['itl_ms']:7.2f} ms  "
              f"{ctx_row['achieved_gbps']:7.1f} GB/s" + (f"  MBU={ctx_row['mbu']:5.1%}" if ctx_row["mbu"] else ""))

    out_dir = REPO / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / f"s1_{tag}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per_request.write(out_dir / f"s1_{tag}_reps.csv", reps)
    memory.write(out_dir / f"s1_{tag}_memory.csv", mem)
    print(f"wrote {csv_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from charts import finish
    except ImportError:
        return
    pre = [r for r in rows if r["sweep"] == "prefill"]
    dec = [r for r in rows if r["sweep"] == "decode"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].loglog([r["tokens"] for r in pre], [r["ttft_ms"] for r in pre], marker="o")
    axes[0].set(xlabel="Prompt length (tokens)", ylabel="Time to first token (ms)", title="Reading the prompt (prefill)")
    axes[1].plot([r["tokens"] for r in dec], [r["itl_ms"] for r in dec], linewidth=0.8)
    if peak_bw:
        axes[1].axhline(cost.weight_bytes / peak_bw * 1e3, linestyle="--", color="gray", label="fastest possible (memory speed limit)")
        axes[1].legend()
    axes[1].set(xlabel="Text length so far (tokens)", ylabel="Time for each new token (ms)", title="Generating tokens (decode)")
    if peak_flops:
        axes[2].semilogx([r["tokens"] for r in pre], [r["mfu"] * 100 for r in pre], marker="o", label="prefill: compute used")
        axes[2].semilogx([r["tokens"] for r in dec], [r["mbu"] * 100 for r in dec], linewidth=0.8, label="decode: memory bandwidth used")
        axes[2].set(xlabel="Text length (tokens)", ylabel="Share of the GPU's peak (%)", title="How hard the GPU works")
        axes[2].legend()
    else:
        axes[2].semilogx([r["tokens"] for r in pre], [r["achieved_tflops"] for r in pre], marker="o")
        axes[2].set(xlabel="Prompt length (tokens)", ylabel="Trillion operations per second", title="Prefill throughput (no --gpu peak)")
    for ax in (axes[0], axes[2]):  # label the measured prompt lengths, not matplotlib's crowded log ticks
        ax.set_xticks([r["tokens"] for r in pre], [str(r["tokens"]) for r in pre])
        ax.set_xticks([], minor=True)
    fig.suptitle(f"Inference Engine with KV Cache: prefill vs decode ({args.model_dir.name} on {info.name})")
    finish(fig, out_dir / f"s1_{tag}.png")


if __name__ == "__main__":
    main()
