"""Replay the four settings and evaluate the exact policy-gradient counterexample."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
import json

from probefork import Oracle
from probefork import quartet
from . import optical_replay, verilog_replay


def measurement_check(order: int, verilog: bool):
    t = quartet.columns(order)
    truth = [list(x) for x in t.rows()]
    if verilog:
        dut = quartet.instrument("circuit", order).as_dict()
        if verilog_replay.replay(dut) != truth:
            raise ValueError("gate-level mismatch")
    panel = quartet.instrument("grating", order).as_dict()
    if optical_replay.replay(panel) != truth:
        raise ValueError("optical disagreement")

    arms = quartet.tables(order)
    rows = [list(t.rows()) for t in arms]
    for r in range(arms[0].m + 1):
        for S in combinations(range(arms[0].m), r):
            counts = [Counter(tuple(w[i] for i in S) for w in tab) for tab in rows]
            if r <= order and any(c != counts[0] for c in counts):
                raise ValueError(f"unequal labeled counts on {S}")
            profiles = [tuple(sorted(c.values())) for c in counts]
            if len(set(profiles)) != 1:
                raise ValueError(f"unequal profiles on {S}")
    wins = [[quartet.payoff(a, i, tree) for tree in (0, 1)] for i, a in enumerate(arms)]
    repeats = t.n // 16
    tile = sum(1 << (16 * j) for j in range(repeats))
    seed = [[8448, 4672], [4608, 8576], [4608, 9472], [8448, 6656]]
    if wins != [[c * tile for c in pair] for pair in seed]:
        raise ValueError("inconsistent policy actions")
    roots = [[v.solved for v in Oracle(t).q(order + 1)] for t in arms]
    for i, row in enumerate(roots):
        if row[:4] != [v * repeats for v in ([3, 4, 5, 4] if i < 2 else [3, 4, 4, 5])]:
            raise ValueError("unexpected ordinary opening")
        if row[4:] != [(3 if order == 2 else 5) * repeats] * (order - 1):
            raise ValueError("unexpected share opening")
    return dict(
        order=order,
        settings=4,
        verilog=verilog,
        bits=t.m * t.n,
        subsets=1 << arms[0].m,
        roots=roots,
        wins=wins,
    )


def stats(hist):
    if hist.total() != 256:
        raise ValueError("missing draws")
    mean = sum(x * count for x, count in hist.items()) / hist.total()
    var = sum((x - mean) ** 2 * count for x, count in hist.items()) / hist.total()
    if mean != Fraction(1, 64):
        raise ValueError("biased gradient")
    return dict(mean=str(mean), variance=str(var), counts={str(x): hist[x] for x in sorted(hist)})


def verify(optimal=False):
    """All twelve ordered-pair laws. Verify all nine derangements."""
    wins = [
        tuple(quartet.payoff(t, i, c, optimal=optimal) for c in (0, 1))
        for i, t in enumerate(quartet.tables())
    ]
    joint = []
    for i, j in permutations(range(4), 2):
        counts = [0] * 8
        for w, a in enumerate(wins[i]):
            for b in wins[j]:
                for r in range(16):
                    counts[4 * w + 2 * (a >> r & 1) + (b >> r & 1)] += 1
        if not optimal and counts != [25, 3, 2, 2, 23, 3, 4, 2]:
            raise ValueError("unequal (action, own return, partner return) law")
        if optimal and [counts[j] + counts[j + 4] for j in range(4)] != [42, 8, 8, 6]:
            raise ValueError("unequal ordered pair law")
        joint.append(dict(pair=[i, j], counts=counts))
    raw = stats(quartet.distribution((1, 0, 3, 2), 0, optimal=optimal))
    if Fraction(raw["variance"]) * 65536 != (556 if optimal else 268):
        raise ValueError("unpaired estimator")
    arms = []
    for js in permutations(range(4)):
        if any(i == j for i, j in enumerate(js)):
            continue
        row = stats(quartet.distribution(js, optimal=optimal))
        expect = 575 if js == (2, 3, 0, 1) else (511 if js[js[0]] == 0 else 543)
        if not optimal:
            expect = 311 if js == (3, 2, 1, 0) else (183 if js[js[0]] == 0 else 247)
        if Fraction(row["variance"]) * 65536 != expect:
            raise ValueError("paired estimator")
        arms.append(dict(partners=js, **row))
    return dict(joint=joint, conventional=raw, paired=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verilog", action="store_true")
    parser.add_argument("--through", type=int, default=4, choices=range(2, 6))
    args = parser.parse_args()
    results = [measurement_check(k, args.verilog) for k in range(2, args.through + 1)]
    print(
        json.dumps(dict(instruments=results, equal_laws=verify(), optimal=verify(True)), indent=2)
    )


if __name__ == "__main__":
    main()
