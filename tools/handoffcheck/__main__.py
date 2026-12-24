"""Check the complete handoff study without importing its evaluator or report code."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import ROOT, require
from .population import load


def audit(folder, pools, recorded=False):
    from . import panels, reports

    weights, states = panels.checkpoints(recorded)
    entries, combined = {}, {}
    for cohort, pool in pools.items():
        arms = {}
        for budget in (3, 4):
            for arm in ("left", "right"):
                name = f"{cohort}-{budget}-{arm}.npz"
                arms[budget, arm], entry = panels.panel(folder, pool, cohort, budget, arm, states)
                entries[name] = entry
                print(
                    f"{name} passed on {entry['episodes']:,} episodes", file=sys.stderr, flush=True
                )
        combined[cohort] = reports.aggregate(arms)
    panels.manifest(folder, weights, entries)
    return summarize(folder, entries, combined, pools)


def summarize(folder, entries, combined, pools):
    from .panels import raw
    from .policies import NAMES, SCORES
    from .reports import verify

    return dict(
        evaluation_sha256=raw(folder / "evaluation.json"),
        panels=len(entries),
        policies=len(NAMES),
        models=len(SCORES),
        histories=sum(sum(v["histories"]) for v in entries.values()),
        vectors=sum(v["vectors"] for v in entries.values()),
        logits=sum(v["vectors"] for v in entries.values()) * len(SCORES),
        episodes=sum(v["episodes"] for v in entries.values()),
        **verify(folder / "tables", combined, pools),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/handoff")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="also rerun the original generator at every declared seed",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recorded", action="store_true", help="use the released scores without Torch"
    )
    mode.add_argument("--cohorts-only", action="store_true", help="stop after the physical inputs")
    args = parser.parse_args()
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    pools, report = load(args.folder, regenerate=args.regenerate)
    if not args.cohorts_only:
        print("All catalog and exclusion checks passed", file=sys.stderr, flush=True)
        report = audit(args.folder, pools, args.recorded)
        reference = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
        require(reference == report, "release summary differs")
        print("Used saved scores" if args.recorded else "Every CPU logit matched", file=sys.stderr)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
