# Benchmarks

One harness, reused from M2 through Phase 5. The same client runs against this engine and vLLM, so
comparisons are fair.

## Workloads

| Workload | Shape | Data | Stresses |
|---|---|---|---|
| **A — Summarize** | ~8,000 tokens in → ~150 out | arXiv papers (`ccdv/arxiv-summarization`) | Prefill (compute-bound) |
| **B — Generate** | ~100 tokens in → ~1,000 out | UltraChat-200k first-turn prompts of 40–250 tokens (ShareGPT's only public copy is one 670 MB JSON; same shape, streams) | Decode (memory-bound) |
| **C — Agent** | Shared system prompt + tool schemas (~3–4K tokens), multi-turn sessions, tool-call pauses | Synthetic generator (`workloads.py`, decision 2) | Prefix reuse, session state, bursty arrivals |
| **Mix — A+B** | A and B interleaved (e.g. 30/70 by request) | Both (`workloads.mix`) | Scheduler fairness, head-of-line blocking |

One in-house client drives all three workloads against any OpenAI-compatible server (ours or vLLM's).
It is cross-checked against `vllm bench serve` in the GPU session (decision 5).

## Tools

| File | What it does |
|---|---|
| `workloads.py` | Builds requests as token ids: `random`, A (arXiv), B (UltraChat), C (agent sessions; JSONL save/load) |
| `client.py` | Open-loop client for any OpenAI-compatible server: gamma arrivals, per-token timestamps, sessions, SLO summary |
| `s0_no_cache.py` … `s6_shared_prefixes.py` | Study scripts (S0–S6); each docstring has the full and the smoke command (g6.xlarge) |
| `ladder.py` | The same requests through every engine, `m0` to `m6` (each from its tag), plus FlashInfer: what each milestone adds on one workload. `--prompt-len N` gives every request exactly N tokens, to compare text lengths |
| `charts.py` | Shared chart finish: legends under the plot, plain numbers on the axes |
| `gpu_use.py` | Share of the GPU's peak compute and memory bandwidth used by prefill and decode in every study, from saved results (and S4's `--step-log`); reads the run's DCGM hardware counters when it logged them, and cuts `ladder.py`'s into engines (`engine_counters`) to compare with the calculated shares. Also writes `requests_<tag>.csv`: every request of every study with its times, tokens, operations and KV |
| `per_request.py` | Writes every request's own queue, prefill, decode, TTFT and TPOT (`*_requests.csv`), for the report's box plots; used by S2, S3 part B, S4, S5 and `ladder.py` |
| `*_reps.csv` (output) | Every repeated timing of S0, S1, S3 part A (`--prefill-reps`, default 20) and S6 part A, for box plots |
| `engine_check.py` | Stops a study that would run on the wrong engine version, and records the version it ran in `engines_<tag>.csv` |
| `crosscheck.py` | Compares numbers that two studies both measured; exits 1 if any pair differs by more than 5% |
| `memory.py` | Peak GPU memory by phase: weights, KV cache holding text, everything else (`*_memory.csv` from S0, S1, S3, S6 and `ladder.py`; S5's is `*_gpu_memory.csv`). Also every engine step's time, tokens, KV and peak memory (`*_steps.csv` from S3 part B, S5, S6 and `ladder.py`) |
| `complete.py` | Exits 1 and names what is missing if a run did not record every request, phase, engine and text length it should |
| `names.py` | The names of the engines and what each adds, for every chart and report. Metric definitions and formulas are in `report.py` (`METRICS`) |
| `report.py`, `report_template.html` | Two interactive HTML reports from a run's result files, one section per engine in order: a short one for a demo (`--out`; opens with a one-page executive summary (`exec.summary` in the text file) and then all engines side by side: average, median, p95 and p99 of TTFT, TPOT, prefill and decode time per request, and of MFU, MBU and KV cache over time, plus peak memory; each engine's own charts are folded away; the online copy has a notes box under every chart, saved under the chart's `key`) and one with every chart, table and check (`--full`), with the written findings from a JSON file |
| `n1_layouts.py` | N1: starts our server or vLLM's with one split of the model (tensor or pipeline parallel), sends the same requests to each, and records TTFT, TPOT, throughput and every GPU's use |
| `n1_check.py` | N1: `answers` compares a split model's answers with the reference's (a difference is allowed only at a near-tie); `files` names what a run failed to record |
| `allreduce.py` | N1, D1: time for the GPUs of one machine to add their results, per message size and per engine step |
| `g2_quality.py` | G2 quality gate (perplexity + GSM8K) with baseline save/check. `--engine final` scores the final engine (tag `m6` with FlashInfer) on GSM8K, all questions at once; `--baseline <file>` compares with any earlier result |

```bash
python -m minillm.server --model-dir models/Llama-3.1-8B --timeline-log results/timeline.jsonl &
python benchmarks/client.py --base-url http://127.0.0.1:8000 --workload b --tokenizer models/Llama-3.1-8B \
    --num 1200 --rate 2 --out results/b.jsonl
```

## Standard sweeps

Every study runs its milestone's own engine from a git worktree at that tag (S0 `m0`, S1 `m1`, S2 `m2`, S3 `m3`, S4 `m3` and
`m4`, S5 `m4` and `m5`, S6 `m6`) and stops if `minillm` is any other version (`--any-engine` skips the check). The commands are in
each docstring.

Vary one thing, hold the rest: prompt length (128 → 16K), output length (1 → 2,000), batch/concurrency
(1 → 64), Poisson arrival rate (up to the latency knee), KV memory budget, shared-prefix fraction (0 → 90%).

## Gates and robustness tests

Run before any study is measured (details in the plan's "Testing program"):
- **G0–G2 correctness/quality:** greedy match vs HF, teacher-forced logit tolerance, perplexity + GSM8K subset.
- **R1 cancellation** (M2), **R2 overload/backpressure** (M4), **R3 KV block accounting** (M5),
  **R4 soak** 1–2 h (v1, v1.1, D5).

## Metrics

TTFT p50/p99 · ITL (TPOT) p50/p99 · output tokens/s · goodput (requests/s meeting the SLO) · max
concurrency at SLO · KV memory per request · prefix-cache hit rate · error/rejection/preemption rates ·
prefill MFU · decode MBU. Each request's TTFT is also split into HTTP, tokenization, queue, prefill
and emission.

SLO targets: TTFT p99 ≤ 3 s (A) / 1 s (B, C), TPOT p99 ≤ 50 ms (decision 3).

## Output

Raw results go to `results/` (git-ignored). Each study's summary and charts go to `docs/studies/`.
