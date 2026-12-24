"""Recompute the finite checks for paper/deadline-tight.tex."""

import argparse
import json
from pathlib import Path

from .example import inspect_population, raw_recheck
from .labels import inspect_labels
from .local import inspect_local


def evidence() -> dict:
    return {
        "labels_and_forms": inspect_labels(),
        "local": inspect_local(),
        "prescribed_example": inspect_population(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="emit the recomputed JSON")
    parser.add_argument("--raw", action="store_true", help="also check unmerged batches")
    args = parser.parse_args()
    result = evidence()
    if args.raw:
        count = raw_recheck()
        if count != result["prescribed_example"]["matches"]["batches_including_e"]:
            raise SystemExit("Raw projection coverage differs from grouped coverage")
    if args.print:
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    reference = json.loads(Path(__file__).with_name("checks.json").read_text(encoding="utf-8"))
    if result != reference:
        raise SystemExit("Recomputed evidence differs from checks.json. Inspect with --print.")
    print("Finite deadline checks passed. Evidence matches checks.json.")
    if args.raw:
        print(f"Direct projection also passed on {count:,} batches containing e.")


if __name__ == "__main__":
    main()
