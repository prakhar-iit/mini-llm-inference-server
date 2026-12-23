"""Stop a study that would run on the wrong engine, and record which code it did run.

A study measures one milestone, so `minillm` must be imported from a worktree at that milestone's tag. This compares the
imported tree's src/ with the tag, exits with an error if they differ, and adds a row to results/engines_<tag>.csv,
which the report prints. In-process studies call `require`; for a server study, run this file with the server's environment.

    PYTHONPATH=../minillm-m0/src python benchmarks/engine_check.py S0 m0 --tag smoke
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIELDS = ["study", "expected", "ran", "commit", "match"]


def verify(expected: str) -> dict:
    """{expected, ran, commit, match} for the `minillm` this process imports; exits if it isn't `expected`'s code."""
    import minillm

    root = Path(minillm.__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)  # noqa: E731
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    known = git("rev-parse", "--verify", "--quiet", f"refs/tags/{expected}").returncode == 0
    changed = git("diff", "--quiet", f"refs/tags/{expected}", "--", "src").returncode != 0
    extra = git("ls-files", "--others", "--exclude-standard", "--", "src").stdout.strip()
    if not known or changed or extra:
        raise SystemExit(f"WRONG ENGINE: expected the code of tag {expected}, but minillm comes from {root} "
                         f"(commit {commit}). Run with PYTHONPATH=<worktree at {expected}>/src")
    return {"expected": expected, "ran": expected, "commit": commit, "match": "yes"}


def record(study: str, row: dict, tag: str) -> None:
    path = RESULTS / f"engines_{tag}.csv"
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if (r["study"], r["expected"]) != (study, row["expected"])]
    RESULTS.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows([*rows, {"study": study, **row}])


def require(study: str, expected: str, tag: str) -> None:
    """For a study that runs the engine in its own process: check, record, say so."""
    row = verify(expected)
    record(study, row, tag)
    print(f"{study}: engine {expected} confirmed (commit {row['commit']})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Check that minillm is the code of a milestone's tag")
    p.add_argument("study")
    p.add_argument("expected", help="git tag, such as m0")
    p.add_argument("--tag", required=True, help="the run's tag, as given to the study")
    args = p.parse_args()
    require(args.study, args.expected, args.tag)


if __name__ == "__main__":
    main()
