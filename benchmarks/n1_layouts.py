"""N1: the same requests to one model split in different ways, on our engine and on vLLM (docs/studies/N1-*.md).

Starts a server for one layout, sends each workload, stops it, and writes to --out-dir:
  <name>.json            settings, and a summary per workload: TTFT, TPOT, throughput, and busy %, memory and power per GPU
  <name>_requests.jsonl  every request's own times and output tokens
  <name>_gpus.csv        every GPU, twice a second
  <name>_server.log      what the server printed

Workloads (the same token ids for every layout):
  check     20 prompts, one at a time, 64 tokens each: n1_check.py compares the answers between layouts
  compare   the 100 requests of ladder.py, all at once
  fixed     512 tokens in, 256 out, with 1, 8 and 32 requests always running
  prefill   ten different 2,048-token prompts, one at a time, one token out
  full      100 requests of 1,792 tokens in, 256 out, all at once (session B: enough to fill the KV cache)
  gsm8k     100 GSM8K questions, scored

    python benchmarks/n1_layouts.py --name ours-tp4 --engine ours --tp 4 --model-dir models/Llama-3.1-8B --out-dir results/n1_a
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import RequestRecord, _http, pct, send_request  # noqa: E402

GPU_FIELDS = ["index", "utilization.gpu", "utilization.memory", "memory.used", "power.draw", "clocks.sm"]
MAX_REQUESTS = 128


def server_command(args, port: int) -> list[str]:
    shared = ["--port", str(port), "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", "0.9",
              "--tensor-parallel-size", str(args.tp)]
    if args.engine == "ours":
        if args.pp > 1:
            sys.exit("our engine has no pipeline parallelism yet (D1b)")
        return [sys.executable, "-m", "minillm.server", "--model-dir", args.model_dir, "--device", args.device,
                "--attention-backend", "flashinfer" if args.device == "cuda" else "torch_ref",
                "--max-batch-size", str(MAX_REQUESTS), "--max-waiting", "256", *shared]
    return [args.vllm, "serve", args.model_dir, "--served-model-name", "model", "--pipeline-parallel-size", str(args.pp),
            "--max-num-seqs", str(MAX_REQUESTS), *shared]


class GpuLog:
    """nvidia-smi twice a second in the background; `summary(t0, t1)` describes one workload's time window."""

    def __init__(self, path: Path) -> None:
        self.rows: list[dict] = []
        self.path = path
        self.proc = None
        if shutil.which("nvidia-smi"):
            self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits",
                                          "-lms", "500"], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            values = [v.strip() for v in line.split(",")]
            if len(values) == len(GPU_FIELDS):
                self.rows.append({"time": time.time(), **dict(zip(GPU_FIELDS, values))})

    def summary(self, t0: float, t1: float) -> list[dict]:
        out = []
        for gpu in sorted({r["index"] for r in self.rows}):
            rows = [r for r in self.rows if r["index"] == gpu and t0 <= r["time"] <= t1]
            if rows:
                mean = lambda k: round(statistics.fmean(float(r[k]) for r in rows), 1)  # noqa: E731
                out.append({"gpu": int(gpu), "busy_pct": mean("utilization.gpu"), "memory_busy_pct": mean("utilization.memory"),
                            "power_w": mean("power.draw"), "peak_memory_mib": max(int(r["memory.used"]) for r in rows)})
        return out

    def close(self) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["time", *GPU_FIELDS])
            w.writeheader()
            w.writerows(self.rows)


# ---------- workloads: (requests, how many run at once) ----------


def random_specs(seed: int, n: int, prompt: int, out: int, vocab: int) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)
    return [([rng.randrange(3, vocab) for _ in range(prompt)], out) for _ in range(n)]


def workload(name: str, args) -> list[tuple[str, list[tuple[list[int], int]], int]]:
    """[(label, [(prompt token ids, output tokens)], requests running at once)]"""
    s = args.scale  # below 1 for the quick run that only tests the scripts
    n = lambda x: max(1, round(x * s))  # noqa: E731
    vocab = args.vocab_size or json.loads((Path(args.model_dir) / "config.json").read_text())["vocab_size"]
    # The last ids are special tokens (end of text and so on) in Llama's vocabulary.
    vocab = vocab if args.vocab_size else vocab - 256
    if name == "check":
        reqs = random_text(args, n(20), vocab)
        return [("check", [(p, n(64)) for p in reqs], 1)]
    if name == "compare":
        from ladder import make_workload

        ns = argparse.Namespace(seed=0, prompt_len=None, vocab_size=args.vocab_size, model_dir=args.model_dir, shared=n(512),
                                requests=n(100), out_min=16, out_max=96)
        reqs = [(r["prompt"], r["output"]) for r in make_workload(ns)]
        return [("compare", reqs, len(reqs))]
    if name == "fixed":
        return [(f"fixed-{c}", random_specs(100 + c, n(k), n(512), n(256), vocab), c) for c, k in ((1, 4), (8, 24), (32, 96))]
    if name == "prefill":
        return [("prefill", random_specs(7, n(10), n(2048), 1, vocab), 1)]
    if name == "full":
        return [("full", random_specs(8, n(100), n(1792), n(256), vocab), n(100))]
    if name == "gsm8k":
        from transformers import AutoTokenizer

        from minillm.evals import gsm8k_prompt, load_gsm8k

        tok = AutoTokenizer.from_pretrained(args.model_dir)
        questions, shots = load_gsm8k(n(100), 4)
        reqs = [(tok(gsm8k_prompt(q["question"], shots)).input_ids, n(256)) for q in questions]
        return [("gsm8k", reqs, len(reqs))]
    raise ValueError(name)


def random_text(args, n: int, vocab: int) -> list[list[int]]:
    """Real prompts when there is a tokenizer: on random tokens many next tokens are near-ties, which says nothing."""
    if args.vocab_size:
        return [p for p, _ in random_specs(5, n, 24, 0, vocab)]
    from transformers import AutoTokenizer

    from workloads import workload_b

    return [s.prompt_token_ids for s in workload_b(AutoTokenizer.from_pretrained(args.model_dir), n)]


async def send_all(base: str, model: str | None, specs, at_once: int) -> list[RequestRecord]:
    gate = asyncio.Semaphore(at_once)

    async def one(prompt, out):
        rec = RequestRecord(scheduled_s=0.0)
        async with gate:
            return await send_request(http, base, prompt, out, rec, model)

    async with _http() as http:
        return list(await asyncio.gather(*(one(p, o) for p, o in specs)))


def summarize(records: list[RequestRecord]) -> dict:
    ok = [r for r in records if r.error is None and r.done_ns is not None and r.first_token_ns is not None]
    out: dict = {"requests": len(records), "errors": len(records) - len(ok)}
    if not ok:
        return out
    window = (max(r.done_ns for r in ok) - min(r.sent_ns for r in ok)) / 1e9
    out |= {"seconds": window, "output_tokens": sum(r.output_tokens for r in ok), "tok_s": sum(r.output_tokens for r in ok) / window}
    for key, xs in (("ttft_ms", [r.ttft_s * 1e3 for r in ok]), ("tpot_ms", [r.tpot_s * 1e3 for r in ok if r.tpot_s is not None])):
        if xs:
            out[key] = {"mean": statistics.fmean(xs), **{f"p{q}": pct(xs, q) for q in (50, 95, 99)}}
    return out


def score_gsm8k(args, records) -> dict:
    from transformers import AutoTokenizer

    from minillm.evals import gsm8k_accuracy, gsm8k_prompt, load_gsm8k

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    questions, shots = load_gsm8k(len(records), 4)
    answers = {gsm8k_prompt(q["question"], shots): tok.decode(r.output_token_ids) for q, r in zip(questions, records)}
    acc, rows = gsm8k_accuracy(answers.__getitem__, questions, shots)
    return {"accuracy": acc, "right": [r["pred"] == r["gold"] for r in rows]}


# ---------- the server ----------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpus_free() -> bool:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return all(int(x) < 1000 for x in out.split())


def stop(proc: subprocess.Popen) -> None:
    """End the server and every process it started, then wait for the GPUs' memory: the next layout needs all of it."""
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass
    if shutil.which("nvidia-smi"):
        for _ in range(60):
            if gpus_free():
                return
            time.sleep(1)
        sys.exit("GPU memory still in use a minute after the server stopped")


def main() -> int:
    p = argparse.ArgumentParser(description="One layout of N1: start the server, send the workloads, record everything")
    p.add_argument("--name", required=True, help="names the result files, such as ours-tp4")
    p.add_argument("--engine", choices=["ours", "vllm"], required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--workloads", default="check,compare,fixed,prefill")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--vllm", default=".venv-vllm/bin/vllm")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: to test this script with our engine")
    p.add_argument("--max-model-len", type=int, default=2560)
    p.add_argument("--scale", type=float, default=1.0, help="shrink every workload, to test the scripts quickly")
    p.add_argument("--vocab-size", type=int, help="random prompts, for a tiny test model without a tokenizer")
    p.add_argument("--start-timeout", type=int, default=900)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = lambda end: args.out_dir / f"{args.name}{end}"  # noqa: E731
    runs = [w for name in args.workloads.split(",") for w in workload(name, args)]  # before the server: may download data

    port = free_port()
    base, model = f"http://127.0.0.1:{port}", "model" if args.engine == "vllm" else None
    cmd = server_command(args, port)
    print(" ".join(cmd), flush=True)
    gpus = GpuLog(path("_gpus.csv"))
    result = {"name": args.name, "engine": args.engine, "tp": args.tp, "pp": args.pp, "model": Path(args.model_dir).name,
              "scale": args.scale, "command": cmd, "workloads": {}}
    with open(path("_server.log"), "w") as log:
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                if proc.poll() is not None or time.time() - t0 > args.start_timeout:
                    print(f"server not ready after {time.time() - t0:.0f} s; end of its log:")
                    print("\n".join(path("_server.log").read_text().splitlines()[-30:]))
                    return 1
                try:
                    if httpx.get(base + "/health", timeout=2).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            result["start_s"] = time.time() - t0
            asyncio.run(send_all(base, model, [([5, 6, 7, 8], 8)] * 2, 1))  # warm-up: kernels compile on first use
            with open(path("_requests.jsonl"), "w") as f:
                for label, specs, at_once in runs:
                    a = time.time()
                    records = asyncio.run(send_all(base, model, specs, at_once))
                    s = summarize(records) | {"at_once": at_once, "gpus": gpus.summary(a, time.time())}
                    if label == "gsm8k":
                        s |= score_gsm8k(args, records)
                    result["workloads"][label] = s
                    for (prompt, _), r in zip(specs, records):
                        d = asdict(r) | {"workload": label, "ttft_s": r.ttft_s, "tpot_s": r.tpot_s}
                        if label == "check":
                            d["prompt_token_ids"] = prompt  # n1_check.py looks at the logits where answers part
                        f.write(json.dumps(d) + "\n")
                    print(f"{args.name} {label}: {s.get('tok_s', 0):.1f} tok/s, TTFT {s.get('ttft_ms', {}).get('mean', 0):.0f} ms, "
                          f"TPOT {s.get('tpot_ms', {}).get('mean', 0):.1f} ms, {s['errors']} errors", flush=True)
        finally:
            stop(proc)
            gpus.close()
            path(".json").write_text(json.dumps(result, indent=2))
    return 1 if any(w["errors"] for w in result["workloads"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
