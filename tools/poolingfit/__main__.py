"""Reconstruct the pooling study's optimizer results and training evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.bindingfit.records import decode, same

from . import FOLDER
from .check import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    parser.add_argument("--pilot", action="store_true", help="check seed 233 and eight updates only")
    parser.add_argument("--emit", action="store_true", help="omit the pinned receipt comparison")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cache", type=Path, help="fresh or previously verified private directory")
    group.add_argument("--quick", action="store_true", help="omit the full refits and tie counts")
    args = parser.parse_args()
    result = verify(args.folder, cache=args.cache, quick=args.quick, pilot=args.pilot)
    if not (args.pilot or args.emit):
        expected = decode(Path(__file__).with_name("receipt.json").read_bytes())
        if args.quick:
            expected.pop("max_pool_multiplicity")
        same(result, expected, "training receipt")
    if args.quick:
        print("Checked records and first gradients only.", file=sys.stderr)
    else:
        print("All optimizer replays match the archived arrays.", file=sys.stderr)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
