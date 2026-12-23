"""S0 — cost of no cache.

Without a KV cache, generating the token at position L means a full forward pass over all L tokens.
This script measures:

1. step time vs sequence length: one forward over L tokens, for L in --lengths;
2. cumulative time to generate N tokens from a short prompt, to show the total is quadratic.

Writes results/s0_<tag>.csv and results/s0_<tag>.png. Smoke-run numbers (tiny model, or the 8B on the L4) are for
checking the shape only; the study's numbers come from the H100 (decision 25).

    git worktree add ../minillm-m0 m0   # the study measures M0's own code
    PYTHONPATH=../minillm-m0/src python benchmarks/s0_no_cache.py --model-dir models/Llama-3.1-8B
    PYTHONPATH=../minillm-m0/src python benchmarks/s0_no_cache.py --tiny            # random tiny model, smoke test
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
from minillm.device import select_device
from minillm.model.config import LlamaConfig
from minillm.model.llama import LlamaForCausalLM
from minillm.model.loader import load_model

REPO = Path(__file__).resolve().parent.parent


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def time_forward(model, length: int, vocab: int, device: torch.device, reps: int) -> list[float]:
    """Seconds for each of `reps` forward passes over `length` tokens."""
    ids = torch.randint(0, vocab, (1, length), device=device)
    model(ids)  # warm-up (kernel selection, allocator)
    sync(device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model(ids)
        sync(device)
        times.append(time.perf_counter() - t0)
    return times


@torch.inference_mode()
def memory_use(model, length: int, vocab: int, device: torch.device) -> list[dict]:
    """Peak GPU memory of one step over `length` tokens. Not timed."""
    ids = torch.randint(0, vocab, (1, length), device=device)
    mem = memory.Memory(model, device)
    mem.start()
    model(ids)
    mem.stop("step", 0)
    return mem.rows(length)


@torch.inference_mode()
def time_generation(model, prompt_len: int, new_tokens: int, vocab: int, device: torch.device) -> list[float]:
    """Cumulative seconds after each generated token (greedy, no cache)."""
    ids = torch.randint(0, vocab, (1, prompt_len), device=device)
    cumulative, t0 = [], time.perf_counter()
    for _ in range(new_tokens):
        nxt = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        sync(device)
        cumulative.append(time.perf_counter() - t0)
    return cumulative


def tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
                         rope_theta=10000.0)
    return LlamaForCausalLM(config).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="S0: step time vs sequence length without a KV cache")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", type=Path)
    src.add_argument("--tiny", action="store_true", help="random tiny model (smoke test)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--lengths", default="128,256,512,1024,2048,4096")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--gen-prompt", type=int, default=16, help="prompt length for the cumulative run")
    parser.add_argument("--gen-tokens", type=int, default=256, help="tokens to generate in the cumulative run")
    parser.add_argument("--tag", default=None, help="output name suffix (default: model + device)")
    parser.add_argument("--any-engine", action="store_true", help="skip the check that minillm is this study's milestone")
    args = parser.parse_args()

    info = select_device(args.device)
    if args.tiny:
        model, name = tiny_model().to(info.device, info.dtype), "tiny"
    else:
        model, name = load_model(args.model_dir, info.device, info.dtype), args.model_dir.name
    vocab = model.config.vocab_size
    tag = args.tag or f"{name}_{info.device.type}"
    if not args.any_engine:
        engine_check.require("S0", "m0", tag)
    print(f"S0 on {info.name} ({info.device}, {info.dtype}), model={name}")

    out_dir = REPO / "results"
    out_dir.mkdir(exist_ok=True)

    step_rows, reps, mem = [], [], []
    for length in (int(x) for x in args.lengths.split(",")):
        times = time_forward(model, length, vocab, info.device, args.reps)
        sec = statistics.median(times)
        reps += [{"group": length, "phase": "step", "ms": t * 1e3} for t in times]
        step_rows.append((length, sec))
        mem += memory_use(model, length, vocab, info.device)
        print(f"  L={length:>6}  TTFT = every step={sec * 1e3:9.2f} ms")

    cumulative = time_generation(model, args.gen_prompt, args.gen_tokens, vocab, info.device)
    print(f"  generated {args.gen_tokens} tokens in {cumulative[-1]:.2f} s")

    csv_path = out_dir / f"s0_{tag}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "x", "seconds"])
        w.writerows(("step_time", length, sec) for length, sec in step_rows)
        w.writerows(("cumulative", i + 1, sec) for i, sec in enumerate(cumulative))
    per_request.write(out_dir / f"s0_{tag}_reps.csv", reps)
    memory.write(out_dir / f"s0_{tag}_memory.csv", mem)
    print(f"wrote {csv_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from charts import finish
    except ImportError:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot([r[0] for r in step_rows], [r[1] * 1e3 for r in step_rows], marker="o")
    a.set(xlabel="Text length so far (tokens)", ylabel="Time for each new token (ms)", title="Without a cache, longer text makes every token slower")
    b.plot(range(1, len(cumulative) + 1), cumulative)
    b.set(xlabel="Tokens generated", ylabel="Total time (seconds)", title="Total time to generate an answer")
    fig.suptitle(f"Study S0: generating without a KV cache ({name} on {info.name})")
    finish(fig, out_dir / f"s0_{tag}.png")


if __name__ == "__main__":
    main()
