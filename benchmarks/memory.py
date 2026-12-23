"""GPU memory (HBM on an H100, GDDR6 on an L4) by phase, split into weights, KV cache and everything else.

PyTorch's allocator keeps the peak since the last reset, on the CPU side, so reading it doesn't wait for the GPU. "Other"
is working space, plus KV memory that an engine reserved but hasn't filled. Memory PyTorch holds but isn't using, and the
CUDA driver's own, are not counted; `nvidia-smi` (the once-per-second log) includes both.

With `core_step`, every engine step is also kept: its time, work, KV and peak memory (`*_steps.csv`). gpu_use.py turns those
rows into compute and bandwidth shares.
"""

from __future__ import annotations

GB = 1e9
STEP_FIELDS = ["group", "step", "phase", "ms", "requests", "prefill_tokens", "decode_tokens", "text_tokens", "kv_gb", "peak_gb"]
BLOCK = 16  # tokens per KV block, M5 and later
FIELDS = ["group", "phase", "weights_gb", "kv_gb", "other_gb", "peak_gb"]


class Memory:
    def __init__(self, model, device) -> None:
        self.on = device.type == "cuda"
        self.weights = sum({p.data_ptr(): p.numel() * p.element_size() for p in model.parameters()}.values())
        self.peak: dict[str, int] = {}
        self.kv: dict[str, int] = {}
        self.steps: list[dict] = []
        self.last = None

    def start(self) -> None:
        if self.on:
            import torch

            torch.cuda.reset_peak_memory_stats()

    def stop(self, phase: str, kv_bytes: int, **step) -> None:
        """End one step of `phase`, with `kv_bytes` of KV cache holding text; keeps each phase's largest values.
        With `step` (STEP_FIELDS), the step itself is kept too."""
        peak = None
        self.kv[phase] = max(self.kv.get(phase, 0), kv_bytes)
        if self.on:
            import torch

            peak = torch.cuda.max_memory_allocated()
            self.peak[phase] = max(self.peak.get(phase, 0), peak)
            torch.cuda.reset_peak_memory_stats()
        if step:
            self.steps.append({"phase": phase, "kv_gb": kv_bytes / GB, "peak_gb": None if peak is None else peak / GB, **step})

    def core_step(self, core, kv_per_token: int) -> None:
        """After `core.step()`: keep what its newest step record says. The engine needs step_log=True."""
        r = core.step_log[-1] if core.step_log else None
        if r is None or r is self.last:  # the step had nothing to run
            return
        self.last = r
        blocks = getattr(r, "kv_blocks_used", 0)  # M5 and later hold whole blocks, shared ones once
        self.stop("prefill" if r.prefill_tokens else "decode", (blocks * BLOCK or r.kv_tokens_used) * kv_per_token, step=r.step,
                  ms=r.duration_ns / 1e6, requests=r.num_seqs, prefill_tokens=r.prefill_tokens, decode_tokens=r.decode_tokens,
                  text_tokens=r.kv_tokens_used)

    def step_rows(self, group) -> list[dict]:
        return [{"group": group, **s} for s in self.steps]

    def rows(self, group) -> list[dict]:
        """One row per phase; empty without a CUDA device, where there is nothing to measure."""
        return [{"group": group, "phase": p, "weights_gb": self.weights / GB, "kv_gb": self.kv[p] / GB,
                 "other_gb": (peak - self.weights - self.kv[p]) / GB, "peak_gb": peak / GB} for p, peak in self.peak.items()]


def kv_bytes_per_token(model) -> int:
    cfg = model.config
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head * next(model.parameters()).element_size()


def write(path, rows: list[dict], fields: list[str] = FIELDS) -> None:
    import csv

    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
