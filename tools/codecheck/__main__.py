"""Rebuild exact support and minimum local message records."""

import argparse
import gzip
import json
from pathlib import Path

from .audit import audit, require

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("examples", "five", "six", "seven"))
    parser.add_argument("--resolution", type=int, choices=range(3), nargs="+", default=[0, 1, 2])
    parser.add_argument("--limit", type=int, default=1000000)
    parser.add_argument("--save", type=Path, help="write to a new output path instead of checking")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    for r in args.resolution:
        summary, rows = audit(args.cohort, r, args.limit, args.progress)
        base = (args.save or HERE / "results") / f"{args.cohort}-{r}"
        expected = base.with_suffix(".json")
        archive = base.with_suffix(".jsonl.gz")
        stats = json.dumps(summary, indent=2) + "\n"
        records = "".join(json.dumps(row, separators=(",", ":"))+"\n" for row in rows).encode()
        if args.save:
            args.save.mkdir(exist_ok=True, parents=True)
            require(not expected.exists() and not archive.exists(), "already present", base)
            with archive.open("xb") as f:
                f.write(gzip.compress(records, mtime=0))
            with expected.open("x", encoding="utf-8") as f:
                f.write(stats)
        else:
            require(json.loads(stats) == json.loads(expected.read_bytes()), "statistics", base)
            require(gzip.decompress(archive.read_bytes()) == records, "records", base)
        print(args.cohort, r, summary["totals"], flush=True)


if __name__ == "__main__":
    main()
