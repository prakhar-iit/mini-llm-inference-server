"""GPU memory (HBM on an H100, GDDR6 on an L4) by phase, split into weights, KV cache and everything else.

PyTorch's allocator keeps the peak since the last reset, on the CPU side, so reading it doesn't wait for the GPU. "Other"
is working space, plus KV memory that an engine reserved but hasn't filled. Memory PyTorch holds but isn't using, and the
CUDA driver's own, are not counted; `nvidia-smi` (the once-per-second log) includes both.
"""

from __future__ import annotations

GB = 1e9
FIELDS = ["group", "phase", "weights_gb", "kv_gb", "other_gb", "peak_gb"]


class Memory:
    def __init__(self, model, device) -> None:
        self.on = device.type == "cuda"
        self.weights = sum({p.data_ptr(): p.numel() * p.element_size() for p in model.parameters()}.values())
        self.peak: dict[str, int] = {}
        self.kv: dict[str, int] = {}

    def start(self) -> None:
        if self.on:
            import torch

            torch.cuda.reset_peak_memory_stats()

    def stop(self, phase: str, kv_bytes: int) -> None:
        """End one step of `phase`, with `kv_bytes` of KV cache holding text; keeps each phase's largest values."""
        self.kv[phase] = max(self.kv.get(phase, 0), kv_bytes)
        if self.on:
            import torch

            self.peak[phase] = max(self.peak.get(phase, 0), torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()

    def rows(self, group) -> list[dict]:
        """One row per phase; empty without a CUDA device, where there is nothing to measure."""
        return [{"group": group, "phase": p, "weights_gb": self.weights / GB, "kv_gb": self.kv[p] / GB,
                 "other_gb": (peak - self.weights - self.kv[p]) / GB, "peak_gb": peak / GB} for p, peak in self.peak.items()]


def write(path, rows: list[dict]) -> None:
    import csv

    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
