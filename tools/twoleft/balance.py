"""Exact cost of requiring a most balanced test at any subset of three purchases."""

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE.parents[1] / "results" / "namedsix" / "population.tsv"
DIGEST = "70cbd7ad77b80924a95cc5dfca8415ed1e6872525bf98628b93e211a0a45b4c0"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def profile(support, expected):
    """Return eight maxima. Set bit i to require balance on purchase i+1."""
    words = tuple(w for w in range(64) if support >> w & 1)

    @cache
    def visit(live, remaining):
        if len(live) <= 1 or not remaining:
            return (int(len(live) == 1),) * (1 << remaining)

        # Keep actions with no informative split out of the menu. Each
        # child independently maximizes over all its permitted decisions.
        scores = {}
        balances = {}
        for j in range(6):
            a = tuple(w for w in live if not (w >> j & 1))
            b = tuple(w for w in live if w >> j & 1)
            if a and b:
                balances[j] = min(len(a), len(b))
                left, right = visit(a, remaining - 1), visit(b, remaining - 1)
                scores[j] = tuple(x + y for x, y in zip(left, right, strict=True))
        require(scores, "indistinguishable complete words")
        if remaining == 3:
            require(tuple(scores[j][0] for j in range(6)) == expected, "forced values differ")

        balanced = max(balances.values())
        result = []
        for later in range(1 << (remaining - 1)):
            result.append(max(v[later] for v in scores.values()))
            result.append(max(v[later] for j, v in scores.items() if balances[j] == balanced))
        return tuple(result)

    values = visit(words, 3)
    visit.cache_clear()
    require(values[7] == 0, "a fully balanced tree certified a row")
    require(values[4] < values[0], "a final balanced test attained the optimum")
    for mask in range(8):
        for bit in (1, 2, 4):
            require(values[mask | bit] <= values[mask], "adding a constraint helped")
    return values


def summarize(hist):
    mass = sum(w for count, w in hist.values())
    solved = sum(value * w for (n, optimum, value), (count, w) in hist.items())
    rate = sum(Fraction(value * w, n) for (n, optimum, value), (count, w) in hist.items())
    drops = Counter()
    optimal = zero = 0
    for (_, target, best), (count, w) in hist.items():
        drops[target - best] += w
        optimal += count * (target == best)
        zero += count * (best == 0)
    return {
        "optimal_representative_arms": optimal,
        "zero_representative_arms": zero,
        "optimal_weight": drops[0],
        "zero_weight": sum(w for (_, _, v), (_, w) in hist.items() if not v),
        "mean_count": str(Fraction(solved, mass)),
        "mean_rate": str(rate / mass),
        "loss_histogram": dict(sorted(drops.items())),
        "cells": [[*key, *hist[key]] for key in sorted(hist)],
    }


def check():
    require(sha256(TABLE.read_bytes()).hexdigest() == DIGEST, "different support population")
    hist = [{} for _ in range(8)]
    pairs = records = 0
    with TABLE.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            records += 1
            n, weight = int(row["n"]), int(row["weight"])
            pairs += weight
            for name, forced in (("x", "qa"), ("y", "qb")):
                support = int(row[name])
                require(support.bit_count() == n, "different population size")
                values = profile(support, tuple(map(int, row[forced].split(","))))
                for mask, best in enumerate(values):
                    key = n, values[0], best
                    count, total = hist[mask].get(key, (0, 0))
                    hist[mask][key] = count + 1, total + weight
    require((records, pairs) == (150, 1_520_640), "incomplete coverage")
    tasks = {}
    for mask, h in enumerate(hist):
        name = "".join(str(i + 1) for i in range(3) if mask >> i & 1) or "none"
        tasks[name] = summarize(h)
    return {
        "source_sha256": DIGEST,
        "representative_arms": 2 * records,
        "total_weight": 2 * pairs,
        "cell_fields": ["n", "optimum", "constrained", "representative_arms", "weight"],
        "balanced_purchases": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", dest="emit", action="store_true", help="emit recomputed JSON")
    args = parser.parse_args()
    data = check()
    text = json.dumps(data, indent=2) + "\n"
    if args.emit:
        print(text, end="")
        return
    require(text == (HERE / "balance.json").read_text(), "different balance evidence")
    print("balanced purchases   optimal arms   zero arms   weighted mean rate")
    for key, row in data["balanced_purchases"].items():
        print(
            f"{key:>18} {row['optimal_representative_arms']:>14}"
            f"{row['zero_representative_arms']:>12} {row['mean_rate']:>20}"
        )


if __name__ == "__main__":
    main()
