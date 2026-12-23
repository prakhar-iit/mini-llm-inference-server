# D1 — Tensor parallelism

**Milestone:** D1 · **Compared against:** the same engine on one GPU · **Date:** code 2026-12-23; not run on a GPU

## Setup
- Hardware: g6.12xlarge (4× L4, PCIe) for correctness and a learning run (session A of [N1](N1-70b-on-two-l4-nodes.md));
  p5.48xlarge (8× H100, NVLink) for study numbers.
- Model / dtype: Llama-3.1-8B, bf16, FlashInfer
- Workload: N1's workloads 1 to 3
- Commands:
  - `python -m minillm.server --model-dir models/Llama-3.1-8B --attention-backend flashinfer --tensor-parallel-size 4`
  - Both, with timings: `scripts/aws/sessions/n1_a.sh`
  - Gate: `pytest -m slow tests/test_tensor_parallel.py` (G1b: 2 and 4 GPUs against one)

## Checked so far (CPU, tiny random models, fp32; G1a)
2026-12-23, `tests/test_tensor_parallel.py`, one process per rank:
- Logits of the split model match the whole model within 1e-4, on 2 ranks (4 model variants) and 4 ranks (1 variant).
- A server on 2 ranks gives the same tokens as one, with batching, a shared prefix and preemption.
- Losing one rank is noticed.
- Removing the all-reduce, or loading the wrong heads, makes these tests fail.

Not checked: NCCL, bf16, FlashInfer with split heads, the 8B, and any speed.

## Prediction (written before running)
On L4s, decode step at one request, at 75% of peak memory speed: about 71 / 40 / 25 ms on 1 / 2 / 4 GPUs. The whole lm_head
(1 GB) is read on every GPU, so 4 GPUs read 4.5 GB each, not 3.8 GB. The share of the step spent in the 64 all-reduces is the
unknown: PCIe has no NVLink to lean on.

## Result
Not run.
