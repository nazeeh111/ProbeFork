"""Verify exact values from archived physical placement tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DEFAULT, canonical, report, rows, source, specifications
from .values import analyze, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--print", action="store_true", help="emit aggregate counts")
    out.add_argument("--rows", action="store_true", help="emit one JSON object per instrument")
    args = parser.parse_args()
    source(args.root)
    results = {}
    for name in specifications():
        population, _, _ = rows(args.root, name)
        records = [analyze(row) for row in population]
        results[name] = summarize(records)
        if args.rows:
            for r in records:
                print(canonical(r))
    report(results, "values.json", args.print)
    if not args.print and not args.rows:
        n = sum(r["systems"] for r in results.values())
        count = sum(r["policies"] for r in results.values())
        print(f"Verified {n:,} pairs with {14 * n:,} forced openings.")
        print(f"Counted {count:,} shared decision trees, including stops.")


if __name__ == "__main__":
    main()
