# mini-llm-inference-server

An LLM inference server built from scratch, one optimization at a time. Every milestone comes with a
study that predicts, measures and explains how that step changes latency and throughput. The single-GPU
engine is then taken distributed: tensor parallelism, cache-aware routing, prefill/decode
disaggregation, multi-node serving, and finally a 1T-parameter MoE model (Kimi K2).

Full roadmap, in build order: [`docs/distributed_inference_plan.md`](docs/distributed_inference_plan.md)
(see "Implementation order" for the step-by-step checklist and "Testing program" for the gates).

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | Setup: budget, AWS G-quota, Llama access, dev env | In progress: budget and quotas (decisions 20, 21) open |
| 1a | Core engine M0–M6 (KV cache, server, batching, continuous batching, paged KV, prefix caching) → **v1** | M0–M6 built and tagged `m0`–`m6`; S0–S6 scripts smoke-tested on EC2 (3B, L4, 2026-12-23), 8B smoke run and official runs pending; session plan in `scripts/aws/sessions/v1.md` (~7 h on one H100); session A (L4 smoke run) rerun on the 3B with every study on its own engine version (2026-12-23), 3 of 22 cross-checks disagree because the L4 runs compute-limited work up to 14% slower from run to run (most likely its 72 W power limit), not because of the engines; R4 soak and session B scripts not written |
| 1b | M7–M10 (chunked prefill, CUDA graphs, quantization, speculative decoding) → v1.1 | Parked 2026-12-23, with the remaining v1 runs |
| 2 | Distributed on one node (TP, router, P/D disaggregation, KV tiering, reliability) | D1 (tensor parallelism) [written](docs/studies/D1-tensor-parallelism.md), passes on CPU; not run on GPUs |
| 3 | Multi-node cluster and cluster-scale prompt caching | **Next: N1**, Llama 70B on two 4-GPU L4 machines, with our engine and vLLM; [planned](docs/studies/N1-70b-on-two-l4-nodes.md), session A scripted, not run |
| 4 | Production stacks (vLLM + llm-d / Dynamo on EKS), self-host vs API cost study | — |
| 5 | Capstone: Kimi K2 (MLA + MoE, expert parallelism) | — |

### Results so far

[`docs/report/index.html`](docs/report/index.html): every engine side by side, one GPU, the same 100 requests: from 8 to 802 output
tokens per second (download it and open it in a browser). These are trial numbers, Llama-3.2-3B on one NVIDIA L4, 2026-12-23. The
official ones will come from Llama-3.1-8B on an H100 (decision 25).

### Names

Charts, reports and the course call each engine by name, from `benchmarks/names.py`. Code and files keep the short
codes: milestones M0–M6 (git tags `m0`–`m6`) and studies S0–S6.

| Name | Git tag | Study |
|---|---|---|
| Naive Inference Engine | `m0` | S0 |
| Inference Engine with KV Cache | `m1` | S1 |
| Inference Engine with API Server Latency | `m2` | S2 |
| Inference Engine with Static Batching, KV Cache | `m3` | S3 |
| Inference Engine with Continuous Batching, KV Cache | `m4` | S4 |
| Comparison: Static Batching vs Continuous Batching | `m3`, `m4` | S4 |
| Inference Engine with Continuous Batching, KV Cache, PagedKV Cache | `m5` | S5 |
| Inference Engine with Continuous Batching, KV Cache, PagedKV Cache, Prefix Cache | `m6` | S6 |
| Inference Engine with Continuous Batching, KV Cache, PagedKV Cache, Prefix Cache, Flash Attention (FlashInfer) | `m6` with `--attention-backend flashinfer` | S5 part C |

The Flash Attention engine uses FlashInfer. PyTorch's standard attention can already pick a FlashAttention kernel in the engines
before PagedKV Cache, so what is new is a fast kernel that reads the paged cache in place.

All of these run on a single node with a single GPU.

## Layout

```
src/minillm/
  device.py        # device + dtype selection (cuda / cpu)
  parallel.py      # tensor parallelism: how weights are split, all-reduce (D1)
  model/           # model code: Llama first (M0), DeepSeek-V3 / Kimi K2 later (Phase 5)
  cache/           # every KV cache: contiguous (M1/M3), slots (M4), paged pool (M5), prefix cache (M6)
  attention/       # attention backends: torch reference (all devices) + FlashInfer (CUDA); paged metadata
  engine/          # scheduler, block manager, engine core (M3–M6)
  server/          # OpenAI-compatible API + streaming (M2)
tests/             # one suite, runs on every tier
benchmarks/        # workload generators (A summarize, B generate, C agent) and runners
docs/
  distributed_inference_plan.md
  codebook/        # the engine's code, one idea at a time: model, KV cache, paged cache, batching (notebook + page, built by build.py)
  report/          # the executive report of the 3B trial run, and its summary text (a copy; raw results stay in results/)
  course/          # the learning course (HTML) built from src/ by build.py; mirrors the artifact
  studies/         # one note per study: S0, S1, ...  (copy _TEMPLATE.md)
  decisions/       # design decision log
scripts/aws/       # instance setup and scripted benchmark sessions
```

## Development tiers

Everything runs on EC2, except that the CPU tests (`pytest`, tiny models) may also run in a cloud session's container.
The MacBook is only an editor: no tests, smoke runs or studies run on it (decided 2026-11-14).

| Tier | Machine | Use it for |
|---|---|---|
| 1 | AWS g6.xlarge (1× L4) / g6.12xlarge (4× L4) | Development, `pytest`, smoke runs, CUDA path, multi-GPU correctness, N1 (two g6.12xlarge); no study numbers |
| 2 | AWS p5.4xlarge (1× H100) | Scripted runs only: Phase 1 official numbers (S0–S11) |
| 3 | AWS p5.48xlarge (8× H100); p5en (8× H200) for Kimi K2 | Scripted runs only: Phases 2–4 performance, multi-node; Phase 5 |

Every study in a chain runs on one GPU; when the GPU changes, the baseline is remeasured (decision 25).

## Quick start (g6.xlarge)

```bash
uv venv && source .venv/bin/activate     # Python 3.12, pinned in .python-version
uv pip install -e ".[dev,cuda]"
pytest -q -rs                    # skips list unfinished milestone work ("not implemented yet: M0 ...")
python -m minillm.device        # prints the device and dtype this machine will use
hf auth login && python scripts/download_model.py   # Llama-3.1-8B into models/, ~16 GB (gated: request access first)
```

`--tensor-parallel-size N` splits the model across N GPUs of one machine (D1; tested on CPU only so far).

Run the server (OpenAI-compatible; the engine runs in its own process):

```bash
python -m minillm.server --model-dir models/Llama-3.1-8B --port 8000
curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 20, "stream": true}'
```

M5c (flash-attn) installs separately; see `pyproject.toml` (decision 7).

## Rules

- Predict before measuring; write the gap down in `docs/studies/`.
- Correctness gate at every milestone: greedy output matches Hugging Face at batch 1, and logits stay
  within tolerance under batching. Compare on the same device only.
- Llama-3.1-8B is the model for every study; the L4 runs tests and smoke runs only, and every study number comes
  from the H100 (decision 25).
- Every change updates every doc it affects, including the course. See `CLAUDE.md`.

## References

[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) and
[mini-sglang](https://github.com/sgl-project/mini-sglang) are used for comparison, not copied.
