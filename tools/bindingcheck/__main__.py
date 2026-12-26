"""Rebuild the information hierarchy, seed values and finite checks of both extensions."""

import argparse
import json
from pathlib import Path

from . import EXPECTED, require
from .affine import opening_bounds
from .evidence import controls, verify
from .premises import premises
from . import width

RECEIPT = Path(__file__).with_name("verified.json")


def facts():
    result = {"width": width.check(), "rejected": controls()}
    result["seeds"] = {name: verify(name) for name in sorted(EXPECTED)}
    result["opening_premises"] = {n: premises(n) for n in ("opening7", "pinned8")}
    result["affine_bounds"] = {
        name: {arm: opening_bounds(name, i) for i, arm in enumerate("AB")}
        for name in ("opening7", "pinned8")
    }
    result["plain"] = {f"{name}-{d}": verify(name, d)
                       for d in (1, 2) for name in sorted(EXPECTED)}
    result["codes"] = {f"{name}-{d}": verify(name, d, codes=True, projections=d <= 2)
                       for d in (1, 2, 3) for name in ("opening7", "pinned8")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="emit a new receipt instead of comparing")
    parser.add_argument("--recount-width", action="store_true",
                        help="rerun the full C++17 six-test placement census")
    parser.add_argument("--scratch", default=Path("work/bindingcheck"), type=Path)
    parser.add_argument("--deep", action="store_true",
                        help="also verify all projections at k=5 and direct values through k=7")
    args = parser.parse_args()
    result = facts()
    if args.recount_width:
        require(result["width"] == width.compare(args.scratch), "width comparison")
    if args.deep:
        for name in ("opening7", "pinned8"):
            for d in (3, 4, 5):
                verify(name, d, codes=True, projections=d == 3)
    if args.print:
        print(json.dumps(result, sort_keys=True, indent=2))
    else:
        require(result == json.loads(RECEIPT.read_text(encoding="utf8")), "binding receipt")
        print("Six seeds, twelve plain lifts, six coded lifts and the recorded census verified.")
        if args.recount_width:
            print("Placement filters matched all 21 records.")
        if args.deep:
            print("Coded openings verified through order seven.")


if __name__ == "__main__":
    main()
