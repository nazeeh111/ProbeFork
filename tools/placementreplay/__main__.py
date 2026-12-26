"""Run an independent placement reconstruction or compare a sealed result."""

import argparse
import json
from pathlib import Path

from . import ARCHIVE, HERE, logical, require
from .compare import compare
from .replay import receipt, replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ARCHIVE, help="fit and evaluation folder")
    p.add_argument("--pilot", action="store_true", help="use training-only pilot")
    stages = p.add_mutually_exclusive_group()
    stages.add_argument(
        "--independent",
        type=Path,
        metavar="FILE",
        help="write a fresh reconstruction before inspecting deployment outputs",
    )
    stages.add_argument("--compare", type=Path, metavar="FILE", help="compare a saved reconstruction")
    p.add_argument("--print", action="store_true", help="print the new receipt without comparing it")
    args = p.parse_args()
    if args.compare:
        saved = json.loads(args.compare.read_bytes())
        record = saved["data"]
        require(logical(record) == saved["digest"], "altered reconstruction")
    else:
        record = replay(args.folder, args.pilot)
    if args.independent:
        args.independent.parent.mkdir(parents=True, exist_ok=True)
        with args.independent.open("x", encoding="utf8") as output:
            json.dump(dict(data=record, digest=logical(record)), output, allow_nan=False)
        print("Independent reconstruction", logical(record))
        return
    rejected = compare(args.folder, args.pilot, record)
    report = receipt(record)
    report["rejected"] = rejected
    data = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.print:
        print(data, end="")
    else:
        if not args.pilot:
            require((HERE / "evidence.json").read_text() == data, "reconstruction receipt")
        print(
            "Checked",
            report["counts"]["paths"],
            "world trajectories and",
            report["tables"]["contrasts"],
            "paired contrasts.",
        )
        print("Rejected", rejected, "deliberate changes.")


if __name__ == "__main__":
    main()
