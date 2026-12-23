"""Tensor parallelism (D1, decision 26): one model split across the GPUs of one machine, Megatron style.

Every GPU ("rank") runs every layer, on its own share of the heads and of the MLP:

    q, k, v, gate, up   split by output (weight rows):    each rank computes some of the heads / MLP features
    o, down             split by input (weight columns):  each rank computes a partial sum of the output
    all-reduce          adds the partial sums, after o and after down: two per layer

So hidden states are complete and identical on every rank after each block, and RoPE, the norms, the embedding and
lm_head run whole on every rank. Attention between a rank's heads needs no communication, and each rank's KV cache
holds only its own KV heads.

`LlamaConfig.shard(size)` gives the per-rank shapes; the model and the KV cache are built from it unchanged.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

# Dimension of the weight [out_features, in_features] that is split. Everything else is kept whole.
_SPLIT_DIM = {"q_proj": 0, "k_proj": 0, "v_proj": 0, "gate_proj": 0, "up_proj": 0, "o_proj": 1, "down_proj": 1}


class TensorParallel:
    """This process's place in the group. The default is one GPU, where every method does nothing."""

    def __init__(self, rank: int = 0, size: int = 1) -> None:
        if not 0 <= rank < size:
            raise ValueError(f"rank {rank} is outside a group of {size}")
        self.rank, self.size = rank, size

    @classmethod
    def init(cls, rank: int, size: int, device_type: str, init_method: str) -> TensorParallel:
        """Join the group; returns once every rank has. NCCL between GPUs, gloo between CPU processes (tests)."""
        if size > 1:
            dist.init_process_group("nccl" if device_type == "cuda" else "gloo", init_method=init_method,
                                    rank=rank, world_size=size)
        return cls(rank, size)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """Add x over all ranks, in place."""
        if self.size > 1:
            dist.all_reduce(x)
        return x

    def min(self, value: int, device: torch.device) -> int:
        """The smallest `value` any rank has: ranks must agree on the number of KV blocks."""
        if self.size == 1:
            return value
        t = torch.tensor(value, dtype=torch.long, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t)

    def shard(self, name: str, weight):
        """This rank's part of the full weight `name`. `weight` is a tensor or a safetensors slice, which reads
        only that part from disk."""
        dim = _SPLIT_DIM.get(name.split(".")[-2]) if self.size > 1 else None
        if dim is None:
            return weight[:]
        shape = weight.shape if isinstance(weight, torch.Tensor) else weight.get_shape()
        n = shape[dim] // self.size
        part = slice(self.rank * n, (self.rank + 1) * n)
        return weight[part] if dim == 0 else weight[:, part]


ONE_GPU = TensorParallel()
