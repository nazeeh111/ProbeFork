"""Exact, post-training checks for a joint reporter on finite noiseless tables.

Using the actual saved parameters, certify the three decision regions.
An isolated reader can be tested after arbitrary realizable transcripts
even when the trained acquisition policy would select different tests.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .signals import csv_text
from .study import SEEDS, TRAIN, emit, require


def report_conditions(weights, rows=None):
    """Sufficient conditions on all cardinalities 1..rows, or all finite sizes.

    Use reciprocal size x=1/s in (0,1/2] on nonsingletons. All logit
    differences to be bounded are affine functions of x. Strict wins on
    both ends are a sufficient guarantee at every intermediate size.
    """
    a, b, c, d, e, f, g = map(Fraction, weights["verdict"])
    low = Fraction(0) if rows is None else Fraction(1, rows)
    endpoints = (low, Fraction(1, 2))
    margins = {
        "unique": min(a + b - c - d, a + b - e - f),
        "tie": min(c + d * x - max(a + b * x, e + f * x) for x in endpoints),
        "open": min(g, min(e + f * x + g - max(a + b * x, c + d * x) for x in endpoints)),
    }
    scores = weights["membership"]
    # At most four purchases, so these five signs cover every candidate.
    oriented = [Fraction(scores[0]), *(-Fraction(s) for s in scores[1:])]
    margins["inclusion"] = min(oriented)
    return margins


def counterexample(weights, limit=None):
    """A finite failing report type, or a proof by affine inequalities for every size.

    Set errors record a number of mismatches. The other errors record a
    surviving set size. A limit can restrict the latter to 1..limit.
    """
    from math import ceil, floor

    for i, v in enumerate(weights["membership"]):
        if (i == 0 and v < 0) or (i > 0 and v >= 0):
            return "set", i
    a, b, c, d, e, f, g = map(Fraction, weights["verdict"])
    if a + b < max(c + d, e + f):
        return "same", 1
    failures = []
    # delta(s) = slope*s + offset is the preferred logit minus a competitor's
    # logit times s. The last action on an unresolved record can always have
    # one dissenting row and the remaining columns constant.
    for kind, slope, offset, strict in (
        ("same", c - a, d - b, True),
        ("same", c - e, d - f, False),
        ("split", e + g - c, f - d, True),
    ):
        value = 2 * slope + offset
        if value < 0 or (strict and value == 0):
            first = 2
        elif slope < 0:
            root = -offset / slope
            first = ceil(root) if strict else floor(root) + 1
        else:
            continue
        if limit is None or first <= limit:
            failures.append((first, kind))
    if not failures:
        return "none", 0
    size, kind = min(failures)  # "same" before "split" at equal size
    return kind, size


def challenge(weights, limit=22):
    """Verify a concrete bad report on an artificial, realizable public transcript."""
    from probefork import Observation, Table, verify

    from .portable import JointPolicy, deployment

    code, value = counterexample(weights, limit=limit)
    if code == "none":
        return None
    if code == "set":
        table = Table(2, (2,) * max(1, value))
        history = tuple((j, 0) for j in range(table.m))
    elif code == "same":
        table = Table(2, (2,)) if value == 1 else Table(value, (0,))
        history = ((0, 0),)
    else:
        table = Table(value, (0, 1))
        history = ((0, 0),)
    require(table.survivors(history) > 0, "inconsistent stress record")
    policy = JointPolicy(deployment(weights))
    proposed = policy(Observation(table, history, 0))
    require(not verify(table, history, proposed, budget=len(history)), "invalid counterexample")
    return proposed


def run(folder, *, pilot=False):
    output = []
    for seed in [107] if pilot else SEEDS:
        for mode in TRAIN:
            weights = json.loads((folder / "training" / f"{mode}-{seed}.json").read_text())[
                "weights"
            ]
            inf = report_conditions(weights)
            fin = report_conditions(weights, 22)
            failure, size = counterexample(weights)
            require(
                failure == "none" or min(inf.values()) <= 0, "contradictory reporting guarantee"
            )
            through = challenge(weights) is None
            require(through or min(fin.values()) <= 0, "finite contradiction")
            output.append(
                dict(
                    seed=seed,
                    mode=mode,
                    set_certified=int(failure != "set"),
                    all_sizes=int(failure == "none"),
                    through_22=int(through),
                    counterexample=failure,
                    size_or_disagreements=size,
                    **{k + "_margin": float(v) for k, v in inf.items()},
                )
            )
    emit(folder / "certificates.csv", csv_text(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.folder, pilot=args.pilot)
