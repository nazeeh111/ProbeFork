"""Verify each feedback channel with independent finite trees and public episodes."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from . import controls, recurrence, require, wide
from .verify import finite

SECTIONS = [f"{kind}-{k}" for kind in ("core", "guarded") for k in range(3, 7)] + [
    "wide",
    "controls",
    "unrestricted",
]


def run(key):
    if key == "unrestricted":
        return recurrence.run()
    if key == "wide":
        return wide.run()
    if key == "controls":
        return controls.run()
    kind, k = key.split("-")
    return finite(int(k), kind == "guarded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", choices=SECTIONS)
    parser.add_argument(
        "--print", action="store_true", help="emit recomputed JSON instead of comparing"
    )
    opts = parser.parse_args()
    baseline = (
        None
        if opts.print
        else json.loads(Path(__file__).with_name("verified.json").read_text(encoding="utf-8"))
    )
    data = {}
    for key in opts.only or SECTIONS:
        data[key] = run(key)
        if baseline is not None:
            require(data[key] == baseline[key], "recorded results differ", key)
            print(key, "passed", flush=True)
        gc.collect()
    if opts.print:
        print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
