# N1 — Llama 70B on two 4-GPU L4 machines

**Milestone:** N1 · **Compared against:** the same model in other layouts, and the 8B on one GPU · **Date:** planned
2026-12-23, not run · **Status:** session A is scripted, B is not; nothing started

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
| Machines | 2× g6.12xlarge: 4× L4 (24 GB each, PCIe, no NVLink), 48 vCPUs, 40 Gbps network |
| Network | Same availability zone, cluster placement group, private addresses, all traffic allowed only between the two |
| Models | Llama-3.1-8B (16 GB); Llama-3.3-70B-Instruct in bf16 (about 141 GB) and FP8 (about 71 GB) |
| Launch | Ours: `--tensor-parallel-size` on one machine; across two, to be built with D1b. vLLM's own multi-node mode (`--nnodes 2 --node-rank 0/1 --master-addr`, `--headless` on the second); Ray is the fallback |
| Weights | Copied once to our private S3 bucket, then to each machine's local disk |
| Results | Uploaded to S3 after every test; each machine switches itself off at the end and after a hard time limit |

**Does the 70B fit?** Each GPU holds 141 ÷ 8 ≈ 17.7 GB of weights. With 92% of its memory usable and about 1 GB of working
space, 3.6 GB per GPU is left: about 28 GB of KV cache in total. At 320 KB per token that is about 87,000 tokens, or 42
requests of 2,048 tokens. One machine alone (96 GB) can't hold the bf16 weights.
That is for vLLM. Our engine keeps the embedding and lm_head whole, about 1.6 GB more per GPU, which leaves about 16 GB of KV
cache in total.

A third machine would give about 4× the KV cache for 1.5× the cost, but no faster answer for one user. Considered and dropped on
2026-12-23: two are enough to learn the mechanics.

**Workloads (fixed before the run, same token ids for every layout)**
1. The 100 requests of the single-GPU engine comparison (about 617 tokens in, 58 out), all at once.
2. 512 tokens in, 256 out, at 1, 8 and 32 requests at a time.
3. One request with a 2,048-token prompt, to time prefill alone.
4. Session B only: 100 requests of 1,792 tokens in, 256 out, all at once: about 205,000 tokens of KV, more than fits, so the KV
   cache is the limit.

Record TTFT, TPOT and throughput (average, median, p95, p99), GPU use and memory per GPU, and network bytes per second.

## Commands
From the laptop, once the instance is up (ask before starting it):

```bash
RUN=n1_a scripts/aws/sessions/session_a.sh push  <ip>
RUN=n1_a scripts/aws/sessions/session_a.sh login <ip>     # Hugging Face token, typed there
RUN=n1_a S3_RESULTS=s3://<bucket>/<run name> scripts/aws/sessions/session_a.sh start <ip>
```

`scripts/aws/sessions/n1_a.sh` runs session A: setup, every script once at a tiny size, correctness on GPUs, then the timings
(`benchmarks/allreduce.py`, `n1_layouts.py`, `n1_check.py`). If a correctness check fails, our engine's timings are skipped. The
instance stops at the end, and after 4 hours in any case. Tested 2026-12-23 on CPU with a tiny model and our engine only: the vLLM
and GPU steps have never run.

**How session B will span two machines:** machine 1 (rank 0) takes the requests, schedules them and runs layers 1 to 40 on its 4 GPUs;
machine 2 runs layers 41 to 80, picks the token and returns it. All 8 GPU processes join one group through machine 1's private
address. Two batches take turns, so both machines have work.

## The runs
| # | Machines | Model | Layout | Question |
|---|---|---|---|---|
| A1 | 1 | 8B | 1 GPU | Baseline |
| A2 | 1 | 8B | TP=2, TP=4 | How much does TP help over PCIe? |
| A3 | 1 | 8B | PP=4 | TP or PP inside one machine without NVLink? |
| A4 | 1 | 70B FP8 | TP=4 | **Is the second machine needed at all?** |
| B0 | 2 | none, then 8B | NCCL all-reduce test, then TP=4 × PP=2 | Does the cluster work, before the 70B is loaded? |
| B1 | 2 | 70B bf16 | **TP=4 × PP=2** | The main result |
| B2 | 2 | 70B bf16 | TP=8 across both | What does splitting every layer over the network cost? |
| B3 | 2 | 70B bf16 | PP=8 | Least communication, longest pipeline |
| B4 | 2 | 70B bf16 | TP=4 × PP=2, second machine stopped mid-run | What fails, and how long is recovery? |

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
| 70B bf16, TP=4 × PP=2, time per token | Two stages in turn: 2 × 59 = 118 ms at peak | about 160 ms, over the 50 ms target |
| Data between machines, TP=4 × PP=2 | One hidden state per token: 8,192 × 2 bytes = 16 KB; 34 MB for a 2,048-token prompt | about 7 ms per prompt: hardly visible |
| Data between machines, TP=8 | Two all-reduces in each of 80 layers = 160 per step | at least 1 s more on a 2,048-token prompt, against about 2 s of computing; decode also waits for 160 network round trips |

Expected conclusion: TP inside a machine and PP between machines wins clearly, and **FP8 on one machine beats bf16 on two**
in time per token and in cost.

## Before the first session
- [x] TP in our engine, passing on CPU (2026-12-23)
- [ ] G1b on 2 and 4 real GPUs: the first thing session A runs
- [ ] PP in our engine (D1b), before session B
- [ ] Meta's licence for Llama-3.3-70B-Instruct accepted on Hugging Face (separate from the 8B's)
- [ ] vCPU limit for running on-demand G instances raised from 48 to at least 96: 144 requested 2026-12-23, waiting for AWS. Session A fits in 48
- [x] Confirmed from AWS (2026-12-23): $4.60 an hour, 4 × 940 GB of local disk, 192 GB of RAM, 40 Gbps, EFA and cluster placement
      groups supported, offered in us-east-1a, b, c, d and f
- [ ] Decide whether to use EFA (the same 40 Gbps, but less delay per message; needs its driver and NCCL plugin) or plain TCP
- [ ] Budget alert raised above the $10 it is set to
- [x] Session A scripts written and tested on CPU (2026-12-23)
- [ ] Session B scripts: launch on both machines, tests, upload, shutdown

## Time and cost (estimates, at about $4.60 an hour per machine, AWS list price)
| Session | Runs | Time | Cost |
|---|---|---|---|
| A: one machine | A1 to A4 | about 3 h | about $14 |
| B: two machines | B0 to B4 | about 4 h | about $37 |
| Buffer for a failed launch | | | about $25 |
| **Total** | | | **about $50, at most $75** |

Session A, with both engines: 2.5 to 3 h expected, $18.40 at its 4-hour limit. Session B was estimated for vLLM alone; re-estimate it
when its scripts exist.

Go / no-go: session B starts only if every layout in session A passed its correctness check. B1 starts only if B0's all-reduce
test and the 8B both ran across the two machines.

## Result
Not run.

## What it motivates next
Moonlight-16B on one g6.12xlarge (MLA and experts, K1 to K3),
and Kimi K2 in one booked session on 8 H200s.
