"""Reconstruct the study without importing training, evaluation or environment code."""

import argparse
from pathlib import Path
import sys

from . import ROOT, require
from .comparison import compare_deployments
from .controls import corruptions
from .run import create, encode, validate
from .symmetry import small, symmetries
from .tables import verify


def check(folder, replay, *, pilot):
    header = validate(folder, replay, pilot=pilot)
    print("Checking every archived tree and score", file=sys.stderr, flush=True)
    deployments = compare_deployments(folder, replay, header)
    tables = {} if pilot else verify(folder, replay, header)
    print("Checking invariance and sensitivity to corruption", file=sys.stderr, flush=True)
    return {
        "summary": header,
        "deployments": deployments,
        "tables": tables,
        "symmetries": symmetries(folder, pilot=pilot),
        "small_supports": small(),
        "rejected_changes": corruptions(folder, replay, header),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/binding")
    replay = parser.add_mutually_exclusive_group(required=True)
    replay.add_argument("--save", type=Path, help="new directory for independent reconstructions")
    replay.add_argument("--read", type=Path, help="directory produced by a previous --save")
    parser.add_argument(
        "--independent",
        action="store_true",
        help="end before opening archived scores, decisions or summary statistics",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        dest="emit",
        help="print independent evidence instead of comparing the bundled receipt",
    )
    parser.add_argument("--pilot", action="store_true", help="check only a seed 233 training pilot")
    args = parser.parse_args(argv)
    if args.independent and (args.read or args.emit):
        parser.error("--independent requires --save and cannot be paired with --print")
    if args.save:
        create(args.folder, args.save, pilot=args.pilot)
        if args.independent:
            print("Independent reconstruction complete")
            return
    results = check(args.folder, args.read or args.save, pilot=args.pilot)
    evidence = encode(results)
    if args.emit or args.pilot:
        sys.stdout.buffer.write(evidence)
    else:
        expected = Path(__file__).with_name("evidence.json")
        require(evidence == expected.read_bytes(), "disagreement with bundled evidence")
        totals = results["deployments"]["totals"]
        print(f"{totals['trees']:,} priority trees and {totals['logits']:,} rounded scores agree.")
        print(f"{len(results['rejected_changes'])} corruptions rejected. Receipt verified.")


if __name__ == "__main__":
    main()
