# 26 — Tensor parallelism in our own engine

**Decided:** 2026-12-23 · **Needed by:** D1, N1 · **Status:** accepted · **Also settles:** decision 13 (pipeline parallelism)

## Choice
- **Build it in our engine before the first 4-GPU session.** vLLM runs beside it, as the engine to compare with. Pipeline
  parallelism (D1b) follows, also in our engine and for any number of stages, before the three-machine session of N1.
- **Split:** heads and MLP width, Megatron style. q, k, v, gate and up by output; o and down by input; an all-reduce after o
  and after down. Embedding, norms and lm_head stay whole on every GPU.
- **One process per GPU, all started by the frontend.** Rank 0 is the engine core of decision 1, unchanged: queue, scheduler,
  block manager, sampling. The others only repeat its forward passes on their own share.
- **Rank 0 sends every step to the workers** (token ids and block tables, msgpack over ZMQ) and only its logits are used.
- **`--tensor-parallel-size N`**; `--kv-cache-gb` is per GPU. All ranks use the smallest pool size any of them finds.

## Why
- Workers take no decisions, so two GPUs can't pick different tokens or evict different blocks.
- The scheduler, prefix cache and paging work as before: a block id means the same block on every GPU, each holding its own
  heads' part.
- ZMQ and not a collective for the step message: an idle worker can wait forever, where a collective would time out.

## Costs
- Whole embedding and lm_head: 2.1 GB per GPU on the 8B, 4.2 GB on the 70B (2.1 GB on each GPU of the first and last
  stage with pipeline parallelism). vLLM
  splits them. Split ours if memory is short for the 70B.
- The head counts must divide by N: 1, 2, 4 or 8 for Llama 8B and 70B.
- If one process dies, the whole model stops: `/health` answers 503. Nothing restarts it (D5).

## Rejected
- **Every rank runs its own scheduler:** no step message, but any difference between ranks (timing, an abort) breaks the model silently.
- **Rank 0 starts the workers:** the engine is a daemon process, which Python doesn't allow to have children.
