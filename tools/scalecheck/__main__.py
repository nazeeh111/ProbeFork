"""Replay the original weights on all 24 residual menus and verify the evidence."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--save", type=Path, help="retain a new independent run in this fresh folder"
    )
    destination.add_argument(
        "--read", type=Path, help="compare an existing independent run without rescoring"
    )
    parser.add_argument(
        "--independent", action="store_true", help="finish before loading the reference"
    )
    args = parser.parse_args()
    if args.read and args.independent:
        parser.error("--independent requires a new run")
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    if args.read:
        from .comparison import compare

        report = json.loads((args.read / "replication.json").read_text())
        compare(args.read, report)
        return

    from .run import recompute

    out = args.save if args.save is not None else {}
    report = recompute(out)
    if args.independent:
        return
    from .comparison import compare

    compare(out, report)


if __name__ == "__main__":
    main()
