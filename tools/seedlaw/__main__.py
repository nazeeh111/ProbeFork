"""Replay post hoc acquisition sensitivity to omitting one optimization seed."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .law import build, controls, require
from .study import BINDING, POOLING, ROOT, report


def show(study, result):
    for label, row in result["contrasts"].items():
        lower, upper = [100 * float(Fraction(x)) for x in row["full"][:2]]
        omitted = [100 * float(Fraction(x[0])) for x in row["omissions"].values()]
        print(
            f"{label:16}  [{lower:+.4f}, {upper:+.4f}]     "
            f"{row['positive_omissions']:2d}/{len(study.seeds)}       "
            f"[{min(omitted):+.4f}, {max(omitted):+.4f}]"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=ROOT / "work/seedlaw")
    parser.add_argument("--study", choices=("binding", "pooling", "both"), default="both")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--controls", action="store_true", help="run small checks only")
    action.add_argument("--print", dest="emit", action="store_true", help="emit reconstructed JSON")
    opts = parser.parse_args()
    studies = [s for s in (BINDING, POOLING) if opts.study in ("both", s.folder)]
    exe = build(opts.scratch) if BINDING in studies else None
    number = controls(exe)
    if opts.controls:
        print(f"{number} bootstrap controls agree.")
        return
    result = {s.folder: report(s, exe) for s in studies}
    if opts.emit:
        print(json.dumps(result, indent=2))
        return
    saved = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
    print("Contrast          Full interval (points)  Positive   Omitted-seed lower range")
    for study in studies:
        actual = result[study.folder]
        require(actual == saved[study.folder], "different bootstrap receipt")
        show(study, actual)
    print("Verified full-sample intervals and every single-seed omission.")


if __name__ == "__main__":
    main()
