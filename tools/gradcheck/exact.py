"""Independent exact check of three four-menu policy gradient witnesses.

Run with Python 3.11+ and the standard library. The trees are in preorder,
with a zero response taking the left branch. No study modules are imported.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, permutations, product

BASE = (43692, 13104, 50112, 64512)
ALT = (8314, 4282, 1594, 2362)
MENUS = tuple((*BASE, e) for e in ALT)
SIMPLE = ((0, 1, 2, 2, 1, 2, 3), (2, 1, 0, 4, 0, 4, 1))
TIED = ((0, 2, 1, 4, 4, 1, 3), (1, 2, 0, 4, 2, 4, 0))
# In the first half the root is 0, in the second half it is 1.
# Duplicates give each independent tie-breaking coin its intended weight.
MIXED = (
    (0, 1, 2, 2, 1, 4, 2),
    (0, 1, 2, 3, 1, 4, 2),
    (0, 1, 2, 3, 1, 4, 2),
    (0, 2, 1, 4, 1, 4, 2),
    (1, 0, 2, 4, 2, 4, 0),
    (1, 0, 2, 4, 2, 4, 0),
    (1, 2, 0, 4, 2, 4, 0),
    (1, 2, 0, 4, 2, 4, 0),
)
DECKS = {"binary": SIMPLE, "deterministic_optimal": TIED, "randomized_optimal": MIXED}
VARIANCE = {
    "binary": (268, 183, 183, 311),
    "deterministic_optimal": (556, 511, 575, 511),
    "randomized_optimal": (748, 799, 751, 735),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def words(order, role):
    """Integers encode the first four bits, auxiliary bits, then the masked bit."""
    n_extra = order - 2
    for extra in range(2**n_extra):
        for i in range(16):
            toggled = (ALT[role] >> i & 1) ^ (extra.bit_count() & 1)
            old = sum((col >> i & 1) << j for j, col in enumerate(BASE))
            yield old + (extra << 4) + (toggled << (4 + n_extra))


def lift(order):
    tables = [tuple(words(order, g)) for g in range(4)]
    width = order + 3
    for table in tables:
        check(len(set(table)) == len(table), "duplicate rows")
        old = tuple(row % (1 << (width - 1)) for row in table)
        check(len(set(old)) * 8 == len(table) * 7, "incorrect resolution")
    for subset in range(1 << width):
        laws = [Counter(v & subset for v in table) for table in tables]
        if subset.bit_count() <= order:
            check(all(law == laws[0] for law in laws), "labeled laws disagree")
        sizes = {tuple(sorted(law.values())) for law in laws}
        check(len(sizes) == 1, "an indexed batch differs")
    for i, j in combinations(range(4), 2):
        changed = [x ^ y for x, y in zip(tables[i], tables[j], strict=True)]
        check(set(changed) == {0, 1 << (width - 1)}, "changed ordinary test")
        check(changed.count(0) == 3 * len(changed) // 4, "wrong intervention size")
    return tables


def openings(table):
    @cache
    def value(survivors, horizon):
        if not horizon or len(survivors) < 2:
            return int(len(survivors) == 1)
        return max(follow(survivors, horizon, j) for j in range(5))

    def follow(live, horizon, j):
        return sum(
            value(tuple(w for w in live if w >> j & 1 == bit), horizon - 1) for bit in (0, 1)
        )

    return tuple(follow(table, 3, j) for j in range(5))


def replay(table, role, tree, order):
    """Transport the tree by relabeling answers and actions at each split."""
    wins = set()
    for truth, row in enumerate(table):
        # Observe the extra bits first. Their parity unmasks the last bit.
        alive = [k for k, x in enumerate(table) if ((row ^ x) >> 4) % (1 << (order - 2)) == 0]
        parity = ((row >> 4) % (1 << (order - 2))).bit_count() & 1
        node = 0
        for depth in (2, 1, 0):
            action = tree[node]
            if action == 4:
                action = order + 2
            elif role & 2 and action in (2, 3):
                action = 5 - action
            following = [k for k in alive if not ((table[k] ^ row) >> action & 1)]
            check(0 < len(following) < len(alive), "unreachable or uninformative purchase")
            alive = following
            response = row >> action & 1
            if action == 0:
                response ^= role & 1
            if action == order + 2:
                response ^= parity
            node += (1 << depth) if response else 1
        if alive == [truth]:
            wins.add(truth)
    return wins


def quantities(name, wins):
    """Exhaustive truth and independent policy draws, including continuation coins."""
    m = len(wins[0])
    policy = range(m)
    sign = tuple(-1 if s < m // 2 else 1 for s in policy)
    gain = [[tuple(int(t in eligible) for eligible in group) for group in wins] for t in range(16)]
    centers = [Q(sum(sum(v[i]) for v in gain), 16 * m) for i in range(4)]
    check(len(set(centers)) == 1, "different expected returns")
    b = centers[0]
    scale = b * 32
    check(scale.denominator == 1, "baseline should be a multiple of 1/32")
    center = int(scale)
    laws = {}
    for i, j in permutations(range(4), 2):
        counts = Counter(
            (sign[t], v[i][t], v[j][k]) for v in gain for t, k in product(policy, repeat=2)
        )
        law = tuple(Q(counts[key], 16 * m**2) for key in product((-1, 1), (0, 1), (0, 1)))
        distance = i ^ j
        check(laws.setdefault(distance, law) == law, "failure of translation symmetry")
    if name == "binary":
        check(
            set(laws.values()) == {tuple(Q(v, 64) for v in (25, 3, 2, 2, 23, 3, 4, 2))},
            "wrong binary episode law",
        )
    if name == "deterministic_optimal":
        rewards = {tuple(u + v for u, v in zip(a[:4], a[4:])) for a in laws.values()}
        check(rewards == {tuple(Q(v, 32) for v in (21, 4, 4, 3))}, "wrong reward law")
    if name == "randomized_optimal":
        check(
            laws[2] == laws[3] == tuple(Q(v, 128) for v in (43, 9, 7, 5, 41, 7, 9, 7)),
            "wrong randomized episode law",
        )

    # Integrate the variance of a single contribution before averaging.
    marginal = []
    for shift in (0, 2, 3):
        law = laws[shift or 2]
        alpha = Q(1, 2) if shift else Q(0)
        values = [
            Q(s, 2) * (r - b - alpha * (other - b))
            for s, r, other in product((-1, 1), (0, 1), (0, 1))
        ]
        avg = sum(p * v for p, v in zip(law, values))
        check(avg == Q(1, 64), "wrong individual mean")
        marginal.append(16384 * sum(p * (v - avg) ** 2 for p, v in zip(law, values)))
    expected = [536, 515, 515] if name == "binary" else [696, 683, 683]
    check(marginal == expected, "wrong individual variances")

    # The ascent gradient multiplied by 512 is integral. This scale combines
    # the 1/4 batch average, signed score 1/2, coefficient 1/2 and 1/32 baseline.
    total = 16 * m**4
    assignments = [tuple(range(4))]
    assignments += [tuple(i ^ delta for i in range(4)) for delta in (1, 2, 3)]
    assignments += [
        pi for pi in permutations(range(4)) if all(i != j and pi[j] != i for i, j in enumerate(pi))
    ]
    check(len(assignments) == 10, "missing assignments")
    first = [0] * len(assignments)
    second = [0] * len(assignments)
    for v in gain:
        for choices in product(policy, repeat=4):
            y = [32 * v[i][k] - center for i, k in enumerate(choices)]
            x = [sign[k] for k in choices]
            g = 2 * sum(u * w for u, w in zip(x, y))
            for shift, pi in enumerate(assignments):
                adjusted = g
                if shift:
                    adjusted -= sum(x[i] * y[j] for i, j in enumerate(pi))
                first[shift] += adjusted
                second[shift] += adjusted**2
    mean = [Q(value, total * 512) for value in first]
    check(set(mean) == {Q(1, 64)}, "nonzero bias")
    variance = tuple(Q(s, total * 512**2) - avg**2 for s, avg in zip(second, mean))
    check(tuple(x * 65536 for x in variance[:4]) == VARIANCE[name], "variance mismatch")

    # Conditional moments give a second computation. c is mean reward and
    # d/2 is the mean product of score and reward on a fixed hidden row.
    d = [[Q(sum(h * r for h, r in zip(sign, row)), m) for row in v] for v in gain]
    c = [[Q(sum(row), m) for row in v] for v in gain]
    for k, pi in enumerate(assignments[1:], 1):
        cc = sum(t[i] * t[j] for t in c for i, j in enumerate(pi)) / 64
        dd = sum(t[i] * t[j] for t in d for i, j in enumerate(pi) if pi[j] == i) / 64
        diff = (b * b - cc + (b * (1 - b) + dd) / 4) / 16
        check(variance[k] == variance[0] + diff, "analytic cross term")
    check(all((v * 65536).denominator == 1 for v in variance), "unexpected denominator")
    return dict(
        outcomes=total,
        expected_reward=str(b),
        expected_gradient=str(mean[0]),
        individual_variance_times_16384=dict(zip(("conventional", "2301", "3210"), expected)),
        variance_times_65536={
            ("".join(map(str, pi)) if i else "conventional"): int(variance[i] * 65536)
            for i, pi in enumerate(assignments)
        },
        joint_tree_reward_partner={k: list(map(str, v)) for k, v in laws.items()},
        identified_rows=[[sorted(s) for s in arm] for arm in wins],
    )


def main():
    seed = lift(2)
    q = [openings(t) for t in seed]
    check(q == [(3, 4, 5, 4, 3)] * 2 + [(3, 4, 4, 5, 3)] * 2, "wrong forced scores")
    decks = {}
    lifts = {order: lift(order) for order in range(3, 6)}
    for name, deck in DECKS.items():
        wins = [[replay(t, i, rule, 2) for rule in deck] for i, t in enumerate(seed)]
        if name != "binary":
            for scores, arm in zip(q, wins, strict=True):
                check(all(len(w) == scores[p[0]] for w, p in zip(arm, deck)), "inferior policy")
        for order, tables in lifts.items():
            for role, t in enumerate(tables):
                for pos, rule in enumerate(deck):
                    got = replay(t, role, rule, order)
                    expected = {i for i in range(len(t)) if i % 16 in wins[role][pos]}
                    check(got == expected, "lift changes reward")
        decks[name] = quantities(name, wins)
    print(json.dumps(dict(orders=[2, *lifts], forced=q, variants=decks), indent=2))


if __name__ == "__main__":
    main()
