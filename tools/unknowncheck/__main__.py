"""Run a separate validation layer for the unknown-instrument benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compare import archive, columns, compute, damage_test, series, summarize
from .controls import controls
from .inputs import DATA, HERE, compare, require
from .physical import physical


def report(result, dest, print_only, verilog=False):
    if print_only:
        print(json.dumps(result, sort_keys=True, indent=2))
        return
    if dest.name == "physical.json" and not verilog:
        saved = json.loads(dest.read_bytes())
        for item in saved["cohorts"].values():
            item.pop("icarus", None)
        require(saved == result, "physical audit changed")
    else:
        compare(dest, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--physical", action="store_true", help="audit apparatus and measurements"
    )
    mode.add_argument(
        "--verilog", action="store_true", help="add independent HDL simulation"
    )
    mode.add_argument(
        "--pilot", action="store_true", help="test on the first training panels"
    )
    parser.add_argument("--reference", type=Path, default=DATA.parent / "reference")
    parser.add_argument(
        "--independent", action="store_true", help="omit producer price checks"
    )
    parser.add_argument(
        "--print", action="store_true", help="emit fresh descriptive totals"
    )
    args = parser.parse_args()
    if args.physical or args.verilog:
        result = physical(args.verilog)
        report(result, HERE / "physical.json", args.print, args.verilog)
        if not args.print:
            print(
                "All 1,856 systems and 801,792 archived measurement positions matched."
            )
            if args.verilog:
                print("Icarus also matched all 552,960 circuit positions.")
    elif args.pilot:
        prices = controls()
        dev = list(series("train", only_training=True))
        result = dict(training=summarize(dev), damage=damage_test())
        if args.print:
            print(
                json.dumps(
                    dict(controls=prices, pilot=result), indent=2, sort_keys=True
                )
            )
        else:
            compare(HERE / "controls.json", prices)
            compare(HERE / "pilot.json", result)
            print("All 2,636,992 two-setting trees and 768 physical trials checked.")
    else:
        cases = compute()
        result = {key: summarize(records) for key, records in cases.items()}
        count = 0
        if not args.independent:
            for key, records in cases.items():
                path = args.reference / (key + ".npz")
                count += archive(path, columns(records))
        report(result, HERE / "reference.json", args.print)
        if not args.print:
            print("Reconstructed 832 systems and 26,624 equally weighted worlds.")
            if not args.independent:
                print(f"Matched {count} optimal values, costs and range endpoints.")


if __name__ == "__main__":
    main()
