"""Reconstruct the three repeated-use examples from their training records."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path

from .data import DEFAULT, digest, report, rows
from .forest import require, verify_swap, word_table
from .values import activation, analyze


def programs(arms, slot):
    """Pair worlds with the same readings. Keep one tree for each outcome vector."""
    x, y, z = arms
    swaps = {i: j for a, b in verify_swap(arms, slot) for i, j in ((a, b), (b, a))}
    require(all(y[i] == z[swaps.get(i, i)] for i in range(16)), "invalid pairing")
    words = x + y
    alt = tuple(range(16)) + tuple(swaps.get(i, i) for i in range(16))

    @cache
    def visit(worlds, left):
        n = len(worlds)
        a = n if len({i % 16 for i in worlds}) == 1 else 0
        b = n if len({alt[i] for i in worlds}) == 1 else 0
        choices = {(a, b, abs(a - b)): (1, ())}
        if left:
            for test in range(7):
                children = [tuple(i for i in worlds if (words[i] >> test) & 1 == v) for v in (0, 1)]
                if not all(children):
                    continue
                lo, hi = (visit(child, left - 1) for child in children)
                for ((p, q, d), (u, t)), ((r, s, f), (v, h)) in product(lo.items(), hi.items()):
                    key = p + r, q + s, d + f
                    count, tree = choices.get(key, (0, (test, t, h)))
                    choices[key] = (count + u * v, tree)
        return choices

    result = visit(tuple(range(32)), 3)
    visit.cache_clear()
    return result


def replay(tree, arms):
    """Read each world separately and regroup actual terminal observations."""
    groups = []
    for other in arms[1:]:
        cells = defaultdict(list)
        for side, table in enumerate((arms[0], other)):
            for name, word in enumerate(table):
                node, log = tree, []
                while node:
                    j, low, high = node
                    require(0 <= j < 7 and j not in dict(log) and len(log) < 3, "bad test")
                    bit = (word >> j) & 1
                    log.append((j, bit))
                    node = high if bit else low
                cells[tuple(log)].append((side, name, word))
        groups.append(cells)
    require(groups[0].keys() == groups[1].keys(), "different histories")
    outcomes = [0, 0, 0]
    for history, here in groups[0].items():
        there = groups[1][history]
        require(
            Counter((s, w) for s, _, w in here) == Counter((s, w) for s, _, w in there),
            "different setting or response laws",
        )
        flags = [int(len({i for _, i, _ in cell}) == 1) for cell in (here, there)]
        for k, score in enumerate((*flags, abs(flags[0] - flags[1]))):
            outcomes[k] += len(here) * score
    return tuple(outcomes)


def timeline(choices_remaining, total, limit):
    """Use absolute regret in expected identifications, counting every visit."""

    def opt(regret):
        vals = {
            (c, d): Fraction(total - c, 64) + (1 - Fraction(d, 32)) * regret
            for c, d in choices_remaining
        }
        low = min(vals.values())
        return low, [p for p, v in vals.items() if v == low]

    regret = Fraction()
    rounds = []
    for n in range(1, 33):
        regret, policies = opt(regret)
        if not rounds or policies != rounds[-1]["optimal"]:
            rounds.append(dict(visits_left=n, optimal=policies, loss=str(regret)))
        if n == 8:
            eight = str(regret)
    value, choices = opt(limit)
    require(value == limit and set(rounds[-1]["optimal"]) <= set(choices), "unstable tail")
    return rounds, eight


def example(row):
    record = analyze(row)
    feedback = record["feedback"]
    arms = tuple(word_table(row["columns"][k]) for k in "xyz")
    outcomes = programs(arms, row["placement"]["slot"])
    require(
        digest(sorted((*k, count) for k, (count, _) in outcomes.items())) == record["inventory"],
        "decision tree census",
    )
    trees = []
    for c, d in feedback["frontier"]:
        scores = min(key for key in outcomes if sum(key[:2]) == c and key[2] == d)
        tree = outcomes[scores][1]
        require(replay(tree, arms) == scores, "unattained pair", c, d)
        trees.append(dict(scores=scores, tree=tree))
    optimal = record["pooled"].wins
    attainable = sorted({(a + b, d) for a, b, d in outcomes}, reverse=True)
    rounds, loss = timeline(attainable, optimal, Fraction(feedback["limiting_loss"]))
    can = next(r["visits_left"] for r in rounds if any(d for _, d in r["optimal"]))
    must = next(r["visits_left"] for r in rounds if all(d for _, d in r["optimal"]))
    require((can, must) == activation(record), "first informative horizon")
    require(loss == feedback["eight_visit_loss"], "recurrence")
    return dict(
        id=row["id"],
        informed=optimal,
        trees=trees,
        first_disclosure=activation(record),
        changes=rounds,
        limit=feedback["limiting_loss"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    data = rows(args.root, "train")[0]
    result = [example(data[i]) for i in (0, 11, 53)]
    report(result, "feedback.json", args.print)
    if not args.print:
        print("Verified all three repeated-use examples and six witness trees.")


if __name__ == "__main__":
    main()
