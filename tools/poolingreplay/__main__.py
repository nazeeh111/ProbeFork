"""Recompute deployment and uncertainty independently with NumPy on a single CPU."""

import argparse
from pathlib import Path
import sys

from . import ROOT, require
from .checks import orientations, tiny
from .compare import deployment
from .controls import negative_controls
from .run import create, validate, encode
from .tables import verify


def check(folder, target, *, pilot_run):
    header = validate(folder, target, pilot_run=pilot_run)
    print("Checking every reported outcome and tied action", file=sys.stderr, flush=True)
    counts = deployment(folder, target, header)
    tables = {} if pilot_run else verify(folder, target, header)
    print("Checking symmetries and deliberate errors", file=sys.stderr, flush=True)
    return {
        "summary": header,
        "matched": counts,
        "tables": tables,
        "orientations": orientations(folder, target, pilot_run=pilot_run),
        "small": tiny(),
        "rejected": negative_controls(folder, target, header),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/pooling")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", type=Path, help="fresh directory for independent reconstruction")
    action.add_argument("--read", type=Path, help="existing independent reconstruction")
    parser.add_argument("--independent", action="store_true", help="stop before opening results")
    parser.add_argument("--print", dest="emit", action="store_true", help="print verification JSON")
    parser.add_argument("--pilot", action="store_true", help="check the training-only pilot")
    opts = parser.parse_args(argv)
    if opts.independent and (opts.read or opts.emit):
        parser.error("--independent requires --save and cannot be paired with --print")
    if opts.save:
        create(opts.folder, opts.save, pilot_run=opts.pilot)
        if opts.independent:
            print("Independent reconstruction complete")
            return
    evidence = check(opts.folder, opts.save or opts.read, pilot_run=opts.pilot)
    output = encode(evidence)
    if opts.emit or opts.pilot:
        sys.stdout.buffer.write(output)
        return
    require(
        Path(__file__).with_name("evidence.json").read_bytes() == output, "different replay receipt"
    )
    counts = evidence["matched"]
    print(f"{counts['trees']:,} priority records and {counts['masks']:,} maximizing sets agree.")
    print(f"{len(evidence['rejected'])} corruptions rejected. Receipt verified.")


if __name__ == "__main__":
    main()
