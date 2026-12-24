"""Check the eight-case information bound with exact finite counts.

Independent of the package's oracle and the correspondence checker. Read the
published witness only after computing the anonymous tables and decisions.
Uses the Python standard library.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/audit/correspondence.json"
OLD = (63, 64, 3, 243)
EXTRA = (234, 233, 230)
ROWS = range(8)


def check(test, message):
    if not test:
        raise ValueError(message)


def tables():
    return [
        [sum(((c >> i) & 1) << k for k, c in enumerate((*OLD, e))) for i in ROWS] for e in EXTRA
    ]


def feasible(columns):
    """Keep all deterministic success sets, including those dominated by others."""

    @cache
    def fill(live, left):
        if live.bit_count() == 1:
            return {live}
        out = {0}
        if left:
            for cut in columns:
                a = live & cut
                if 0 < a < live:
                    out |= {u + v for u in fill(a, left - 1) for v in fill(live - a, left - 1)}
        return out

    return fill(255, 3)


def isolate(words, mask):
    return frozenset(i for i in ROWS if all(i == j or (words[i] ^ words[j]) & mask for j in ROWS))


def matched_laws(words, left_mask, right_mask):
    return tuple(
        Counter((x & left_mask, y & right_mask) for x, y in zip(words[0], target, strict=True))
        for target in words[1:]
    )


def strategy_counts(words, probe):
    """Read the extra bit on both arms and one old bit on the right arm."""
    outcomes = []
    for target in words[1:]:
        observations = []
        for x, y in zip(words[0], target, strict=True):
            discrepancy = bool((x ^ y) & 16)
            old = bool(y & (1 << probe))
            observations.append(discrepancy == old)
        outcomes.append(sum(observations))
    return outcomes


def verify():
    words = tables()
    check(all(sorted(t) == sorted(words[0]) for t in words), "isolated words differ")
    check(len(set(words[0])) == 8, "duplicate row")
    for s in range(32):
        check(len({isolate(t, s) for t in words}) == 1, "named fixed test outcomes differ")
    indices = [[words[0].index(y) for y in arm] for arm in words[1:]]
    wins = feasible((*OLD, EXTRA[0]))
    maximal = sorted(m for m in wins if not any(m != n and (m | n) == n for n in wins))
    check(len(wins) == 49 and maximal == [31, 79, 215, 221], "attainable frontiers")
    # Represent each mask by the local words it certifies. Neither local
    # policy receives the physical row correspondence as an input.
    selects = {m: {w for i, w in enumerate(words[0]) if m >> i & 1} for m in wins}
    for target, e in zip(words[1:], EXTRA[1:], strict=True):
        recovered = {
            sum(1 << i for i, w in enumerate(target) if w in ok) for ok in selects.values()
        }
        check(recovered == feasible((*OLD, e)), "attainable mask mismatch")
    scores = {}
    for x, y in product(wins, repeat=2):
        scores[x, y] = tuple(
            sum(words[0][i] in selects[x] and t[i] in selects[y] for i in ROWS) for t in words[1:]
        )
    maximum = list(map(max, zip(*scores.values(), strict=True)))
    check(maximum == [6, 6] and max(sum(z) for z in scores.values()) == 11, "Bayes bound")
    check(max(min(z) for z in scores.values()) == 5, "deterministic minimax")
    check(scores[215, 215] == (6, 5) and scores[221, 221] == (5, 6), "shared randomized rule")
    # Every observation from up to two fixed readings, including two
    # readings on the same arm, has the same law. Conditioning on the
    # first answer therefore cannot help an adaptive second reading.
    small = 0
    for a, b in product(range(32), repeat=2):
        if a.bit_count() + b.bit_count() <= 2:
            u, v = matched_laws(words, a, b)
            check(u == v, "information with two readings")
            small += 1
    for pair in ((31, 31), (28, 28), (20, 24)):
        u, v = matched_laws(words, *pair)
        shared = set(u) & set(v)
        check(
            sum(u[k] for k in shared) == 4 and all(u[k] == v[k] for k in shared),
            "not an erasure channel",
        )
    # The asymmetric 1+2 experiments also attain the equal-prior bound.
    # The selected old bit stays fixed across all training cases.
    reset_a, reset_b = [strategy_counts(words, k) for k in (2, 3)]
    check(reset_a == [8, 4] and reset_b == [4, 0], "three-reading tests")
    # Under probe 2, choose the second world if any observation
    # disagrees with the first. Under probe 3, choose the first if
    # any observation disagrees with the second.
    opt = []
    for h in range(9):
        chance_a = (Q(reset_a[0], 8) ** h, Q(reset_a[1], 8) ** h)
        chance_b = tuple(1 - Q(8 - x, 8) ** h for x in reset_b)
        p = [(a + b) / 2 for a, b in zip(chance_a, chance_b, strict=True)]
        joint = [
            (p[i] * scores[215, 215][i] + (1 - p[i]) * scores[221, 221][i]) / 8 for i in (0, 1)
        ]
        upper = Q(3, 4) - Q(1, 16 * 2**h)
        check(joint == [upper, upper], "randomized three-reading minimax")
        opt.append(str(upper))
    expected = {
        "columns": [*OLD, *EXTRA],
        "worlds": indices,
        "attainable": sorted(wins),
        "frontier": maximal,
        "joint": [[[scores[x, y][i] for y in maximal] for x in maximal] for i in (0, 1)],
        "each": maximum,
        "blind_sum": max(sum(v) for v in scores.values()),
        "observations": [
            [[a & 28, b & 28] for a, b in zip(words[0], target)] for target in words[1:]
        ],
        "bayes": opt,
    }
    supplied = json.loads(INPUT.read_text())
    check(
        expected == {k: v for k, v in supplied.items() if k != "devices"},
        "published witness differs",
    )
    return {
        "anonymous_word_lists": words,
        "attainable_masks": len(wins),
        "joint_policy_pairs": len(scores),
        "maximal_masks": maximal,
        "fixed_subsets": 32,
        "joint_known": maximum,
        "joint_equal_prior_blind": "11/16",
        "joint_randomized_blind_minimax": "11/16",
        "joint_deterministic_blind_minimax": "5/8",
        "zero_to_two_reading_distributions": small,
        "probe_2_agreements_out_of_eight": reset_a,
        "probe_3_agreements_out_of_eight": reset_b,
        "three_reading_randomized_minimax": opt,
        "complete_pair_bayes": opt,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
