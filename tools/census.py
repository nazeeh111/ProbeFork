"""Extract the complete disjoint-root stratum of the five-test enumeration.

Run from the repository root with python -m tools.census [--output ...].
No third party software is needed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from itertools import combinations
from pathlib import Path

from tools.extrema import recheck

HOME = Path(__file__).resolve().parents[1]
CASES = HOME / "results/census/population.tsv"
FIELDS = ("n", "weight", "support_a", "support_b", "qa", "qb")


def measures():
    """Use the independent enumeration, preserving all multiplicities."""
    tried = 0
    matching = 0
    for (p, q), orbit in recheck.classify():
        for bucket in recheck.families(p, q):
            # h == l gives the two complements of the same last test.
            # Its forced scores agree, so it cannot qualify.
            matching += len(bucket) * 2 * orbit
            for lo, hi in combinations(bucket, 2):
                if not lo & hi:
                    continue
                tried += 1
                weight = 4 * orbit
                matching += weight
                a = (p | lo) | ((q | hi) << 16)
                b = (q | lo) | ((p | hi) << 16)
                x, y = recheck.roots(a)[0], recheck.roots(b)[0]
                if max(x) + max(y) > max(i + j for i, j in zip(x, y, strict=True)):
                    yield a.bit_count(), weight, a, b, tuple(x), tuple(y)
    if (tried, matching) != (155833, 19590876):
        raise ValueError("incomplete enumeration")


def generate():
    total = Counter()
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS)
    cases = sorted(measures())
    for n, mult, a, b, x, y in cases:
        total[n] += mult
        writer.writerow((n, mult, a, b, ",".join(map(str, x)), ",".join(map(str, y))))
    if total != {12: 5760, 14: 25344, 16: 161280, 18: 105216, 20: 58752}:
        raise ValueError(total)
    print(len(cases), "weighted records account for", total.total(), "ordered pairs")
    return out.getvalue()


def read(path=CASES):
    with path.open(encoding="utf-8") as file:
        rows = csv.DictReader(file, delimiter="\t")
        if tuple(rows.fieldnames) != FIELDS:
            raise ValueError("unexpected header")
        for row in rows:
            yield (*(int(row[k]) for k in FIELDS[:4]),
                   *(tuple(map(int, row[k].split(","))) for k in FIELDS[4:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a fresh population to this file")
    args = parser.parse_args()
    data = generate()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as file:
            file.write(data)
    elif data.encode("utf-8") != CASES.read_bytes():
        raise ValueError("population differs from archived evidence")
    else:
        print("Population verified")


if __name__ == "__main__":
    main()
