"""G2 quality gate: WikiText-2 perplexity + GSM8K accuracy for our engine, against an HF baseline.

    # Record the Hugging Face baseline once per model (writes benchmarks/baselines/g2_<model>.json):
    python benchmarks/g2_quality.py --model-dir models/Llama-3.1-8B --engine hf --save-baseline
    # Score our engine and check it against the baseline (exit code 1 if the gate fails):
    python benchmarks/g2_quality.py --model-dir models/Llama-3.1-8B --check
    # Score the engine people use (tag m6 with FlashInfer: every question at once, paged KV, shared prompt text cached):
    PYTHONPATH=../minillm-m6/src python benchmarks/g2_quality.py --model-dir models/Llama-3.1-8B --engine final --check

`--engine ours` is `greedy_generate`, one question at a time, so it checks the model's math only. `--engine final` gives
GSM8K only, because the engine returns tokens, not the probabilities that perplexity needs. Batched bf16 answers may
differ from Hugging Face's word for word with no bug (decision 4), so the gate is accuracy; the count of changed answers is printed.

Pass criterion: perplexity within 1% of the baseline, and GSM8K accuracy within two standard errors
(binomial, at the baseline's accuracy and this run's question count). Quality numbers don't depend on
the GPU, so a baseline from any device is valid; record which device produced it all the same.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from minillm.device import select_device
from minillm.evals import gsm8k_accuracy, gsm8k_prompt, load_gsm8k, perplexity, wikitext_token_ids
from minillm.generate import greedy_generate
from minillm.model.loader import load_model

REPO = Path(__file__).resolve().parent.parent
BASELINES = REPO / "benchmarks" / "baselines"


def paragraph_break_ids(tokenizer) -> tuple[int, ...]:
    """Every vocab token containing a blank line ("\\n\\n"; byte-level BPE spells \\n as "Ċ")."""
    tokens = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    return tuple(i for i, t in enumerate(tokens) if t and "ĊĊ" in t)


def stop_token_ids(tok) -> tuple[int, ...]:
    return paragraph_break_ids(tok) + tuple([tok.eos_token_id] if isinstance(tok.eos_token_id, int) else tok.eos_token_id or [])


def answer_together(core, prompts: list[list[int]], max_new_tokens: int, stop_ids: tuple[int, ...]) -> tuple[list[list[int]], dict]:
    """Every prompt's new tokens from an EngineCore that gets them all at once, and how the engine ran them."""
    from minillm.engine.protocol import AddRequest

    for i, ids in enumerate(prompts):
        core.add_request(AddRequest(str(i), ids, max_new_tokens, stop_token_ids=list(stop_ids)))
    new: list[list[int]] = [[] for _ in prompts]
    finished = cached = most = 0
    while core.has_work():
        out = core.step()
        most = max(most, out.stats.num_running)
        for o in out.outputs:
            new[int(o.req_id)] += o.new_token_ids
            if o.finished:
                assert o.finish_reason in ("stop", "length"), o
                finished, cached = finished + 1, cached + o.num_cached_tokens
    assert finished == len(prompts), f"{finished} of {len(prompts)} requests finished"
    return new, {"most_running": most, "cached_tokens": cached, "prompt_tokens": sum(map(len, prompts)), "preemptions": core.stats().num_preemptions}


def final_engine(model_dir: Path, device, dtype, requests: int, kv_gb: float, max_model_len: int):
    """The final engine as `ladder.py` runs it (m6fi). Stops if `minillm` isn't tag m6's code."""
    from engine_check import verify
    from minillm.attention import get_backend
    from minillm.cache.paged import BLOCK_SIZE
    from minillm.engine.core import EngineCore

    from memory import kv_bytes_per_token

    code = verify("m6")
    model = load_model(model_dir, device, dtype, backend=get_backend("flashinfer"))
    blocks = int(kv_gb * 2**30) // (kv_bytes_per_token(model) * BLOCK_SIZE)
    return EngineCore(model, max_model_len, max_batch_size=requests, num_kv_blocks=blocks), code


def compare(result: dict, base: dict, gsm8k: int) -> list[str]:
    """What fails the gate against `base`; prints how many answers changed."""
    failures = []
    if result["ppl"] is not None:
        if (base["ppl_tokens"], base["window"]) != (result["ppl_tokens"], result["window"]):
            failures.append("perplexity settings differ from the baseline's")
        elif abs(result["ppl"] / base["ppl"] - 1) > 0.01:
            failures.append(f"perplexity {result['ppl']:.4f} vs baseline {base['ppl']:.4f} (more than 1% apart)")
    if gsm8k and "gsm8k_acc" in base:
        p, n = base["gsm8k_acc"], gsm8k
        tol = 2 * math.sqrt(max(p * (1 - p), 1 / n) / n)
        if abs(result["gsm8k_acc"] - p) > tol:
            failures.append(f"GSM8K {result['gsm8k_acc']:.1%} vs baseline {p:.1%} (tolerance ±{tol:.1%})")
        pairs = list(zip(result["gsm8k_preds"], base["gsm8k_preds"], result["gsm8k_gold"]))
        print(f"  GSM8K answers identical to baseline: {sum(a == b for a, b, _ in pairs)}/{len(pairs)}; "
              f"now right, was wrong: {sum(a == g != b for a, b, g in pairs)}; now wrong, was right: {sum(a != g == b for a, b, g in pairs)}")
    elif gsm8k:
        failures.append("the baseline has no GSM8K result")
    return failures


def build_engine(name: str, model_dir: Path, device: torch.device, dtype: torch.dtype, tok, max_new_tokens: int):
    """(logits_fn for perplexity, generate_fn for GSM8K) for our engine or HF's."""
    stop_ids = stop_token_ids(tok)

    if name == "ours":
        model = load_model(model_dir, device, dtype)

        def logits_fn(ids):
            return model(ids.to(device))

        def generate_fn(prompt):
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            return tok.decode(greedy_generate(model, ids, max_new_tokens, eos_token_ids=stop_ids))
    else:
        from transformers import LlamaForCausalLM

        model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()

        @torch.inference_mode()
        def logits_fn(ids):
            return model(ids.to(device)).logits

        @torch.inference_mode()
        def generate_fn(prompt):
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=False, eos_token_id=list(stop_ids), pad_token_id=tok.eos_token_id)
            return tok.decode(out[0, ids.shape[1]:])

    return logits_fn, generate_fn


def git_rev() -> str:
    try:
        return subprocess.run(["git", "describe", "--tags", "--always", "--dirty"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="G2 quality gate: perplexity + GSM8K")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--engine", choices=["ours", "hf", "final"], default="ours")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--ppl-tokens", type=int, default=32768)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--gsm8k", type=int, default=200, help="number of GSM8K test questions (0 to skip)")
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--save-baseline", action="store_true", help="write the result as this model's baseline")
    parser.add_argument("--check", action="store_true", help="compare with the saved baseline; exit 1 on failure")
    parser.add_argument("--baseline", type=Path, help="compare with this result file instead, such as the same run's Hugging Face one")
    parser.add_argument("--kv-gb", type=float, default=2.0, help="final engine: KV cache size, as in ladder.py")
    parser.add_argument("--max-model-len", type=int, default=2048, help="final engine")
    parser.add_argument("--out", type=Path, help="result file (default: results/g2_<model>_<engine>.json)")
    args = parser.parse_args()
    final = args.engine == "final"
    if final and (args.save_baseline or not args.gsm8k):
        parser.error("--engine final is scored on GSM8K, and is never the baseline")

    info = select_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if final:
        core, code = final_engine(args.model_dir, info.device, info.dtype, args.gsm8k, args.kv_gb, args.max_model_len)
    else:
        logits_fn, generate_fn = build_engine(args.engine, args.model_dir, info.device, info.dtype, tok, args.max_new_tokens)
    print(f"G2 · engine={args.engine} · {args.model_dir.name} · {info.name} ({info.dtype}) · {git_rev()}")

    ppl = None
    if not final:
        t0 = time.perf_counter()
        ppl = perplexity(logits_fn, wikitext_token_ids(tok, args.ppl_tokens), window=args.window)
        print(f"  WikiText-2 perplexity ({args.ppl_tokens} tokens, window {args.window}): {ppl:.4f}  "
              f"[{time.perf_counter() - t0:.0f} s]")

    result = {"model": args.model_dir.name, "engine": args.engine, "device": info.name, "dtype": str(info.dtype),
              "git": git_rev(), "ppl": ppl, "ppl_tokens": args.ppl_tokens, "window": args.window}

    if args.gsm8k:
        questions, shots = load_gsm8k(args.gsm8k, args.shots)
        t0 = time.perf_counter()
        if final:
            prompts = [gsm8k_prompt(q["question"], shots) for q in questions]
            new, how = answer_together(core, [tok(p).input_ids for p in prompts], args.max_new_tokens, stop_token_ids(tok))
            answers = dict(zip(prompts, (tok.decode(x) for x in new)))
            generate_fn = answers.__getitem__
            result.update(how, code=code)
            print(f"  code of tag m6 (commit {code['commit']}); up to {how['most_running']} questions at once, {how['cached_tokens']} of "
                  f"{how['prompt_tokens']} prompt tokens from the prefix cache, {how['preemptions']} restarts  [{time.perf_counter() - t0:.0f} s]")

        def progress(done, correct):
            if done % 10 == 0 or done == len(questions):
                print(f"  GSM8K {done}/{len(questions)}: {correct} correct  [{time.perf_counter() - t0:.0f} s]",
                      flush=True)

        acc, records = gsm8k_accuracy(generate_fn, questions, shots, progress)
        print(f"  GSM8K accuracy ({args.gsm8k} questions, {args.shots}-shot): {acc:.1%}")
        result.update({"gsm8k_acc": acc, "gsm8k_n": args.gsm8k, "gsm8k_shots": args.shots,
                       "gsm8k_preds": [r["pred"] for r in records],
                       "gsm8k_gold": [r["gold"] for r in records]})

    out = args.out or REPO / "results" / f"g2_{args.model_dir.name}_{args.engine}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")

    baseline_path = BASELINES / f"g2_{args.model_dir.name}.json"
    if args.save_baseline:
        BASELINES.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(result, indent=2))
        print(f"saved baseline {baseline_path}")

    if args.check or args.baseline:
        failures = compare(result, json.loads((args.baseline or baseline_path).read_text()), args.gsm8k)
        print("G2 PASS" if not failures else "G2 FAIL: " + "; ".join(failures))
        sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
