"""Run from the repository root with python -m tools.signalcheck."""

import argparse
import json
from pathlib import Path
import sys

from .audit import cases, independent
from .direct import require


def rational(x):
    return int(x) if x.denominator == 1 else str(x)


def main():
    tables = {table.name: table for table in cases()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tables, help="run a single case")
    parser.add_argument("--compare", action="store_true", help="also compare package behavior")
    parser.add_argument("--check", action="store_true", help="compare and match verified.json")
    args = parser.parse_args()
    if args.check and args.case:
        parser.error("--check requires the complete experiment")
    results = []
    for key in [args.case] if args.case else tables:
        print(f"Computing {key}", file=sys.stderr, flush=True)
        results.append(independent(tables[key]))
    receipt = {"direct": {a.table.name: a.receipt for a in results}}
    if args.compare or args.check:
        # This is the first point at which the package may be imported.
        from .compare import compare
        receipt["comparison"] = compare(results)
    output = json.dumps(receipt, default=rational, sort_keys=True)
    if args.check:
        archived = json.loads(Path(__file__).with_name("verified.json").read_text())
        require(json.loads(output) == archived, "independent receipt differs from verified.json")
        print("Verified all 12 cases and matched verified.json")
    else:
        print(output)


if __name__ == "__main__":
    main()
