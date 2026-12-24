"""Recompute the finite witnesses and check the marker construction in the proof."""

import argparse
import json
from pathlib import Path

from .check import inspect, require
from .construction import rows
from .structure import layout, slice_bounds

HERE = Path(__file__).resolve().parent


def evidence():
    finite = [inspect(k, list(rows(k))) for k in range(3, 9)]
    require(all(case["fixed"] == 2 for case in finite), "different fixed optimum")
    return {
        "full_enumerations": finite,
        "nonzero_slice_lower_bounds": slice_bounds(),
        "layouts_and_formula_predictions": [layout(d) for d in (6, 7, 14, 15, 16, 21, 32, 48)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--print", dest="emit", action="store_true", help="write recomputed JSON to stdout"
    )
    args = p.parse_args()
    result = evidence()
    text = json.dumps(result, indent=2) + "\n"
    if args.emit:
        print(text, end="")
        return
    require(text == (HERE / "checks.json").read_text(), "stale higher-order checks")
    for case in result["full_enumerations"]:
        print(f"k={case['k']}  N={case['rows']}  A={case['A']}  B={case['B']}")
    print("Fixed count 2 in all six finite checks.")
    print("Nonzero slice lower bounds", result["nonzero_slice_lower_bounds"])
    print(
        "Verified marker layouts for d =",
        [c["d"] for c in result["layouts_and_formula_predictions"]],
    )


if __name__ == "__main__":
    main()
