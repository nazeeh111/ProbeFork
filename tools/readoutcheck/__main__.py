"""Recompute the evidence for six possible settings and three terminal objectives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import compare, controls
from .literal import MODES, SETTINGS
from .transfer import comparison

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="write new JSON to stdout")
    parser.add_argument("--small", action="store_true", help="only check budgets three and four")
    args = parser.parse_args()
    budgets = range(3, 5 if args.small else 7)
    report = dict(
        membership_masks=SETTINGS,
        modes=MODES,
        controls=controls(),
        runs=[compare(h) for h in budgets],
        transfer=[comparison(h) for h in budgets if h <= 5],
    )
    data = json.dumps(report, indent=2, separators=(",", ": ")) + "\n"
    if args.print:
        print(data, end="")
        return
    expected = json.loads((HERE / "evidence.json").read_bytes())
    if args.small:
        expected["runs"] = expected["runs"][:2]
        expected["transfer"] = expected["transfer"][:2]
    if json.dumps(expected, indent=2, separators=(",", ": ")) + "\n" != data:
        raise SystemExit("six-setting receipt mismatch")
    print(
        f"Verified {63 * len(budgets)} message groups across {len(budgets)} budgets, "
        f"all three objectives, all 203 central partitions and the local disclosures. "
        f"Replayed {sum(row['replayed'] for row in report['runs']):,} trials."
    )


if __name__ == "__main__":
    main()
