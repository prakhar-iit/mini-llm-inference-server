"""One forward pass of the engine, and the loop that repeats it on the other GPUs (D1, decision 26).

With tensor parallelism, rank 0 runs the engine core: queue, scheduler, block manager and sampling. Before each
forward pass it sends the step's `StepPlan` (token ids and block tables, a few KB) to every worker over ZMQ. All
ranks then run the same pass on their own share of the model, meeting at the all-reduces. A worker takes no
decisions and its logits are dropped, so ranks can never disagree about a token.
"""

from __future__ import annotations

import torch
import zmq

from ..attention.metadata import AttentionMetadata, SeqStep
from ..cache.paged import PagedKVCache
from .protocol import StepPlan, decode, encode


@torch.inference_mode()
def forward_step(model, cache: PagedKVCache, plan: StepPlan) -> torch.Tensor:
    """Run the plan's tokens through the model, writing their k/v to the pool. Logits [S, 1, V], one per sequence."""
    device = cache.k[0].device
    meta = AttentionMetadata.build([SeqStep(*s) for s in plan.seqs], cache.block_size, device)
    ids = torch.tensor([plan.token_ids], device=device)  # [1, N]: ragged, no padding
    return model(ids, kv_cache=cache.step(meta), last_index=meta.logits_index)


class StepBroadcaster:
    """Rank 0's side: one socket per worker, so a plan sent before a worker connects waits for it."""

    def __init__(self, addrs: list[str]) -> None:
        self._ctx = zmq.Context()
        self._socks = []
        for addr in addrs:
            s = self._ctx.socket(zmq.PUSH)
            s.bind(addr)
            self._socks.append(s)

    def send(self, plan: StepPlan) -> None:
        msg = encode(plan)
        for s in self._socks:
            s.send(msg)

    def close(self) -> None:
        self._ctx.destroy(linger=0)


def run_worker(model, cache: PagedKVCache, addr: str) -> None:
    """Repeat rank 0's steps until this process is stopped."""
    sock = zmq.Context().socket(zmq.PULL)
    sock.connect(addr)
    while True:
        forward_step(model, cache, decode(sock.recv()))
