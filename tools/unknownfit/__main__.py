"""Reproduce all seven policies for each hidden-setting optimization seed."""

import argparse
import json
import sys
from pathlib import Path

from . import DEFAULT, require
from .check import verify
from .circuits import encoding
from .records import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--pilot", action="store_true", help="eight updates on 64 training systems")
    parser.add_argument("--emit", action="store_true", help="skip the final receipt comparison")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="omit optimizer replay")
    group.add_argument("--cache", type=Path, help="fresh or previously verified private directory")
    args = parser.parse_args()
    evidence = verify(args.folder, cache=args.cache, pilot=args.pilot, quick=args.quick)
    if not (args.emit or args.pilot):
        archived = read(Path(__file__).with_name("receipt.json"))
        require(encoding(evidence) == encoding(archived), "changed training receipt")
    if args.quick:
        print("Checked first gradients and training records only.", file=sys.stderr)
    else:
        print("All reconstructed training and checkpoint tensors agree.", file=sys.stderr)
    print(json.dumps(evidence, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
