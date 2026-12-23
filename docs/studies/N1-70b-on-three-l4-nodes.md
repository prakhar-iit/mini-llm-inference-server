# N1 — Llama 70B on three 4-GPU L4 machines

**Milestone:** N1 · **Compared against:** the same model in other layouts, and the 8B on one GPU · **Date:** planned
2026-12-23, not run · **Status:** plan; no scripts yet, nothing started

## Goal
Learn to launch and run inference across machines: tensor parallelism (TP) inside a machine, pipeline parallelism (PP)
between machines, and what the network costs. It comes before Kimi K2 (Phase 5), which adds expert parallelism on top.

Engines: **ours and vLLM**, on the same layouts (decision 26). Ours has TP ([D1](D1-tensor-parallelism.md), tested on CPU only)
and needs PP (D1b) before session B. vLLM shows how far ours is from a production engine, and tells a cluster problem from a
bug in our code. FP8 (A4) is vLLM only: our engine has no quantization.

These are learning results on L4s, not study numbers (decision 25). They are never compared with H100 numbers.

## Setup
| | |
|---|---|
| Machines | 3× g6.12xlarge: 4× L4 (24 GB each, PCIe, no NVLink), 48 vCPUs, 40 Gbps network |
| Network | Same availability zone, cluster placement group, private addresses, all traffic allowed only between the three |
| Models | Llama-3.1-8B (16 GB); Llama-3.3-70B-Instruct in bf16 (about 141 GB) and FP8 (about 71 GB) |
| Launch | Ours: `--tensor-parallel-size` on one machine; across three, to be built with D1b. vLLM's own multi-node mode (`--nnodes 3 --node-rank 0/1/2 --master-addr`, `--headless` on the second and third); Ray is the fallback |
| Weights | Copied once to our private S3 bucket, then to each machine's local disk |
| Results | Uploaded to S3 after every test; each machine switches itself off at the end and after a hard time limit |

**Does the 70B fit?** Each of the 12 GPUs holds 141 ÷ 12 ≈ 11.8 GB of weights. With 92% of its memory usable and about 1 GB of
working space, about 9.3 GB per GPU is left for the KV cache. At 320 KB per token over all GPUs:

| | KV cache | Tokens | Requests of 2,048 tokens |
|---|---|---|---|
| vLLM | about 110 GB | about 337,000 | about 164 |
| Our engine (embedding and lm_head kept whole) | about 90 GB | about 273,000 | about 133 |
| For comparison, two machines with vLLM | about 28 GB | about 87,000 | about 42 |

**Why three machines and not two (2026-12-23):** two are enough to hold the weights, but the weights fill most of them. Nearly
all of the third machine's memory goes to the KV cache: about 4× the cache for 1.5× the hardware. It doesn't make one user's
answer faster. The two-machine layout is not measured, so its numbers above stay estimates.

**Workloads (fixed before the run, same token ids for every layout)**
1. The 100 requests of the single-GPU engine comparison (about 617 tokens in, 58 out), all at once.
2. 512 tokens in, 256 out, at 1, 8 and 32 requests at a time.
3. One request with a 2,048-token prompt, to time prefill alone.
4. 100 requests of 1,792 tokens in, 256 out, all at once: about 205,000 tokens of KV. Workload 1 needs only about 68,000,
   which would leave most of the cache unused.

Record TTFT, TPOT and throughput (average, median, p95, p99), GPU use, memory and KV cache use per GPU, idle time per
pipeline stage, and network bytes per second.

## The runs
| # | Machines | Model | Layout | Question |
|---|---|---|---|---|
| A1 | 1 | 8B | 1 GPU | Baseline |
| A2 | 1 | 8B | TP=2, TP=4 | How much does TP help over PCIe? |
| A3 | 1 | 8B | PP=4 | TP or PP inside one machine without NVLink? |
| A4 | 1 | 70B FP8 | TP=4 | **Is more than one machine needed at all?** |
| B0 | 3 | none, then 8B | NCCL all-reduce test, then TP=4 × PP=3 | Does the cluster work, before the 70B is loaded? |
| B1 | 3 | 70B bf16 | **TP=4 × PP=3** (27 + 27 + 26 layers) | The main result, and how much of the KV cache workload 4 uses |
| B2 | 2 of the 3 | 70B bf16 | TP=8 (TP=12 is impossible: 8 KV heads and 64 heads don't divide by 12) | What does splitting every layer over the network cost? |
| B3 | 3 | 70B bf16 | PP=12 | Least communication, longest pipeline |
| B4 | 3 | 70B bf16 | TP=4 × PP=3, one machine stopped mid-run | What fails, and how long is recovery? |

## Correctness, before any timing counts
- 8B: every layout gives the same greedy answers as one GPU on 20 prompts, or differs only where the top two tokens are
  nearly tied.
- 70B: 100 GSM8K questions on B1, B2, B3 and A4. The bf16 layouts must agree within the noise of 100 questions. FP8 is
  compared with B1 question by question.

## Prediction (written before running)
Peak speeds: L4 memory 300 GB/s; network 40 Gbps = 5 GB/s. Real use is assumed to be about 75% of peak memory speed.

| | Reasoning | Prediction |
|---|---|---|
| 8B decode step, 1 / 2 / 4 GPUs | 16 GB ÷ (GPUs × 300 GB/s) = 54 / 27 / 13 ms at peak | about 71 / 40 / 25 ms; less than perfect because of the all-reduces |
| 70B FP8, TP=4, decode step | 71 GB ÷ 1,200 GB/s = 59 ms at peak | about 80 to 90 ms |
| 70B bf16, TP=4 × PP=3, time per token, one request | Three stages in turn: 3 × 39 = 118 ms at peak | about 160 ms, over the 50 ms target |
| The same, workload 4, decode throughput | Three groups of 33 requests; a stage reads 11.8 GB of weights and about 1.9 GB of KV per step, about 61 ms | about 540 tokens per second while decoding, if no stage waits |
| Data between machines, TP=4 × PP=3 | At each of two handoffs, one hidden state per token: 8,192 × 2 bytes = 16 KB; 34 MB for a 2,048-token prompt | about 7 ms per handoff: hardly visible |
| Data between machines, TP=8 over two machines | Two all-reduces in each of 80 layers = 160 per step | at least 1 s more on a 2,048-token prompt, against about 2 s of computing; decode also waits for 160 network round trips |

Expected conclusion: TP inside a machine and PP between machines wins clearly, and **FP8 on one machine beats bf16 on three**
in time per token. In cost per token under full load they should be close: three machines cost 3× as much, and their larger KV
cache runs several times more requests at once.

## Before the first session
- [x] TP in our engine, passing on CPU (2026-12-23)
- [ ] G1b on 2 and 4 real GPUs: the first thing session A runs
- [ ] PP in our engine (D1b), any number of stages, before session B
- [ ] Meta's licence for Llama-3.3-70B-Instruct accepted on Hugging Face (separate from the 8B's)
- [ ] vCPU limit for running on-demand G instances raised from 48 to 144: requested 2026-12-23, waiting for AWS. Session A fits in 48
- [x] Confirmed from AWS (2026-12-23): $4.60 an hour, 4 × 940 GB of local disk, 192 GB of RAM, 40 Gbps, EFA and cluster placement
      groups supported, offered in us-east-1a, b, c, d and f
- [ ] Decide whether to use EFA (the same 40 Gbps, but less delay per message; needs its driver and NCCL plugin) or plain TCP
- [ ] Budget alert raised above the $10 it is set to
- [ ] Scripts written, and dry-run without GPUs: setup, launch on all three machines, tests, upload, shutdown

## Time and cost (estimates, at about $4.60 an hour per machine, AWS list price)
| Session | Runs | Time | Cost |
|---|---|---|---|
| A: one machine | A1 to A4 | about 3 h | about $14 |
| B: three machines | B0 to B4 | about 4 h | about $55 |
| Buffer for a failed launch | | | about $35 |
| **Total** | | | **about $70, at most $105** |

The times were estimated for vLLM alone. Running both engines adds to them; re-estimate when the scripts exist.

Go / no-go: session B starts only if every layout in session A passed its correctness check. B1 starts only if B0's all-reduce
test and the 8B both ran across the three machines.

## Result
Not run.

## What it motivates next
Moonlight-16B on one g6.12xlarge (MLA and experts, K1 to K3),
and Kimi K2 in one booked session on 8 H200s.
