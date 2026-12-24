"""Integration test of public terminal credit on small exact state spaces.

This stage imports the public API. The reference calculation below uses
lists of row words, first principles for equality, and no policy machinery.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations, product
import json

from probefork import Report, Table, training_credit

from .common import require


def panels(max_n):
    """Quotient column inversion and permutation, and use no duplicate test."""
    for n in range(1, max_n + 1):
        tests = range(1 << (n - 1))
        for m in range(min(len(tests), 3) + 1):
            for columns in combinations(tests, m):
                yield Table(n, columns)


def rejected(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def evaluate(t, totals):
    """Exercise every subset claim and test identifier on all ordered histories."""
    possible = []
    for size in range(t.n + 1):
        for group in combinations(range(t.n), size):
            for v, j in product(("identified", "ambiguous", "unresolved"), (None, *range(t.m))):
                possible.append(Report(v, group, j))
    words = [tuple((mask >> k) & 1 for mask in t.columns) for k in range(t.n)]
    for depth in range(t.m + 1):
        for tests in permutations(range(t.m), depth):
            for readings in product(range(2), repeat=depth):
                h = tuple(zip(tests, readings))
                live = tuple(k for k, w in enumerate(words) if all(w[j] == bit for j, bit in h))
                if not live:
                    require(
                        rejected(lambda: training_credit(t, h, possible[0], budget=depth)),
                        "impossible transcript",
                    )
                    totals["impossible"] += 1
                    continue
                totals["histories"] += 1
                split = {j for j in range(t.m) if len({words[k][j] for k in live}) == 2}
                tag = "unresolved" if split else "identified" if len(live) == 1 else "ambiguous"
                certified = not split
                allowed = split or {None}
                for proposal in possible:
                    correct = (
                        proposal.candidates == live
                        and proposal.verdict == tag
                        and proposal.separator in allowed
                    )
                    expected = int(certified) if correct else -1
                    utility = expected - (0 if certified else 2 * t.n)
                    got = training_credit(t, h, proposal, budget=depth)
                    require(
                        got.conclusive is certified
                        and got.reward == expected
                        and got.utility == utility,
                        f"grade drift {t} {h} {proposal}",
                    )
                    totals["reports"] += 1
                    totals[tag if correct else "invalid"] += 1
                if depth:
                    require(
                        rejected(lambda: training_credit(t, h, possible[0], budget=depth - 1)),
                        "overspend",
                    )
                    totals["overspent"] += 1
                    require(
                        rejected(
                            lambda: training_credit(t, h + h[:1], possible[0], budget=depth + 1)
                        ),
                        "repeat",
                    )
                    totals["repeated"] += 1


def run(max_n=4):
    totals = Counter()
    for t in panels(max_n):
        totals["panels"] += 1
        evaluate(t, totals)
    require(
        totals["reports"]
        == sum(totals[k] for k in ("identified", "ambiguous", "unresolved", "invalid")),
        "report total",
    )
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
