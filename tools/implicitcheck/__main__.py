"""Independent check of the compressed higher-order family.

Use --only NAME to run one bounded section. The default checks all sections
except the optional Gym interface. --print emits recomputed evidence in
place of checking the corresponding sections of verified.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import check
from .cli import cli
from .large import large
from .negative import negative
from .optics import optics
from .small import small

HERE = Path(__file__).resolve().parent
SECTIONS = {
    **{f"dense-{k}": (small, k, True) for k in range(3, 7)},
    **{f"large-{k}": (large, k) for k in (9, 17, 18, 40)},
    **{f"negative-{k}": (negative, k) for k in (3, 18)},
    **{f"optics-{k}": (optics, k) for k in (3, 4, 5, 6, 18, 40)},
    "cli": (cli,),
}


def run(name):
    if name == "gym":
        from .gym import inspect

        return inspect()
    operation, *args = SECTIONS[name]
    return operation(*args)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--only", action="append", choices=(*SECTIONS, "gym"), help="repeat to select sections"
    )
    p.add_argument("--print", dest="emit", action="store_true", help="emit fresh JSON")
    args = p.parse_args()
    cases = args.only or list(SECTIONS)
    check(len(cases) == len(set(cases)), "repeated section")
    expected = None if args.emit else json.loads((HERE / "verified.json").read_bytes())
    output = {}
    for key in cases:
        entry = run(key)
        if expected is not None:
            # Canonicalize tuples and integers used as JSON object keys.
            fresh = json.loads(json.dumps(entry, allow_nan=False))
            check(fresh == expected[key], f"different evidence for {key}")
        print(f"Passed {key}", file=sys.stderr, flush=True)
        output[key] = entry
    if args.emit:
        print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
