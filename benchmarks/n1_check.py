"""N1's checks on the files n1_layouts.py wrote.

    # Do these layouts answer as the reference does? Exit 1 if not.
    python benchmarks/n1_check.py answers results/n1_a --reference ours-tp1 --layouts ours-tp2,ours-tp4 --model-dir models/Llama-3.1-8B
    # Did every layout record everything? Exit 1 and name what is missing.
    python benchmarks/n1_check.py files results/n1_a --expect ours-tp1:check,compare vllm-tp4:compare

Two correct layouts can still pick different tokens where the model is nearly undecided, because 16-bit sums depend on
their order; the texts then go separate ways. So at the first difference the model runs on one GPU, and the difference
is allowed only if both tokens are within MARGIN of its best score (decision 4's limit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from minillm.correctness import MARGIN


def answers(d: Path, name: str) -> list[dict]:
    rows = [json.loads(line) for line in (d / f"{name}_requests.jsonl").read_text().splitlines()]
    return [r for r in rows if r["workload"] == "check"]


def first_difference(a: list[int], b: list[int]) -> int | None:
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def check_answers(args) -> int:
    import torch

    from minillm.device import select_device
    from minillm.model.loader import load_model

    info = select_device(args.device)
    model = None
    failed = False
    reference = answers(args.dir, args.reference)
    for name in args.layouts.split(","):
        other = answers(args.dir, name)
        same = ties = 0
        wrong = []
        if len(other) != len(reference) or not reference:
            wrong.append(f"{len(other)} answers, the reference has {len(reference)}")
        for k, (r, o) in enumerate(zip(reference, other)):
            a, b = r["output_token_ids"], o["output_token_ids"]
            assert r["prompt_token_ids"] == o["prompt_token_ids"], "different prompts"
            i = first_difference(a, b)
            if i is None and a:
                same += 1
                continue
            if i is None or i >= min(len(a), len(b)):
                wrong.append(f"prompt {k}: {len(a)} tokens against {len(b)}")
                continue
            if model is None:
                model = load_model(args.model_dir, info.device, info.dtype)
            ids = torch.tensor([r["prompt_token_ids"] + a[:i]], device=info.device)
            with torch.inference_mode():
                logits = model(ids, last_only=True)[0, -1].float()
            gaps = [(logits.max() - logits[t]).item() for t in (a[i], b[i])]
            if max(gaps) <= MARGIN:
                ties += 1
            else:
                wrong.append(f"prompt {k}, token {i}: scores {gaps[0]:.2f} and {gaps[1]:.2f} below the best")
        print(f"{'FAIL' if wrong else 'PASS'} {name} against {args.reference}: {same} of {len(reference)} answers identical, "
              f"{ties} part at a near-tie, {len(wrong)} wrong")
        for w in wrong:
            print("   ", w)
        failed |= bool(wrong)
    return int(failed)


def check_files(args) -> int:
    missing = []
    for item in args.expect:
        name, workloads = item.split(":")
        f = args.dir / f"{name}.json"
        if not f.exists():
            missing.append(f"{name}: no result")
            continue
        got = json.loads(f.read_text())["workloads"]
        for w in workloads.split(","):
            runs = {k: v for k, v in got.items() if k == w or k.startswith(w + "-")}
            if not runs:
                missing.append(f"{name}: {w}")
            for k, v in runs.items():
                if v["errors"] or "ttft_ms" not in v:
                    missing.append(f"{name}: {k} has {v['errors']} failed requests")
                if not args.no_gpus and not v["gpus"]:
                    missing.append(f"{name}: {k} has no GPU use")
    print("\n".join(["MISSING:", *missing]) if missing else f"complete: {len(args.expect)} layouts")
    return int(bool(missing))


def main() -> int:
    p = argparse.ArgumentParser(description="Checks on N1's result files")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("answers")
    a.add_argument("dir", type=Path)
    a.add_argument("--reference", required=True)
    a.add_argument("--layouts", required=True)
    a.add_argument("--model-dir", required=True)
    a.add_argument("--device", default="auto")
    f = sub.add_parser("files")
    f.add_argument("dir", type=Path)
    f.add_argument("--expect", nargs="+", required=True, metavar="LAYOUT:WORKLOADS")
    f.add_argument("--no-gpus", action="store_true", help="for a test without GPUs")
    args = p.parse_args()
    return check_answers(args) if args.cmd == "answers" else check_files(args)


if __name__ == "__main__":
    sys.exit(main())
