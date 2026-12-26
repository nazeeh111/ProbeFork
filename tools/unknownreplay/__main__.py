"""Replay credit and assessment under an unknown instrument setting."""

import argparse
from pathlib import Path
import sys

from . import ROOT, encode, require
from .checks import direct, mutations
from .compare import check
from .run import create, validate


def compare(folder, target, *, pilot):
    header, seeds = validate(folder, target, pilot=pilot)
    print("Checking public evidence, accounting and intervals", file=sys.stderr, flush=True)
    matches = check(folder, target, header, seeds)
    print(
        "Testing invariance, literal transcripts and changed records", file=sys.stderr, flush=True
    )
    return dict(
        summary=header,
        **matches,
        tests=direct(folder, target, header, seeds),
        rejected=mutations(folder, target, header),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/unknown")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--save", type=Path, help="new directory for independent reconstruction")
    choice.add_argument("--read", type=Path, help="existing reconstruction to compare")
    parser.add_argument("--independent", action="store_true", help="stop before comparison")
    parser.add_argument("--pilot", action="store_true", help="check seed 257 on training examples")
    parser.add_argument("--print", action="store_true", dest="emit", help="print rebuilt receipt")
    args = parser.parse_args()
    if args.independent and (args.read or args.emit):
        parser.error("--independent requires --save and excludes --print")
    if args.save:
        create(args.folder, args.save, pilot=args.pilot)
        if args.independent:
            print("Independent reconstruction complete")
            return
    result = compare(args.folder, args.save or args.read, pilot=args.pilot)
    payload = encode(result)
    if args.pilot or args.emit:
        sys.stdout.buffer.write(payload)
    else:
        require(
            Path(__file__).with_name("evidence.json").read_bytes() == payload, "receipt mismatch"
        )
        fields = result["matched"]
        print(
            f"{fields['live']:,} terminal survivor sets and {fields['maximizers']:,} maximizing sets agree."
        )
        print(f"{len(result['rejected'])} alterations rejected. Receipt verified.")


if __name__ == "__main__":
    main()
