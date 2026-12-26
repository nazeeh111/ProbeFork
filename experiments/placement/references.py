"""Reference acquisition rules with the same public models, costs and priorities."""

from __future__ import annotations

from fractions import Fraction
from functools import cache

import numpy as np

from experiments.unknown.data import require
from experiments.unknown.references import RULES as EARLIER, baseline
from probefork import Table, UnknownOracle
from tools.unknownavoid.classical import RULES as SHORT, plans

GOALS = ("specimen", "assisted", "joint")
RULES = tuple("expert" if k == "assisted" else k for k in EARLIER)+(
    "replan", "ordinary_replan", "ordinary", "guess", "potential", "shared", "hand",
)


def names(s):
    return (s & 65535) | (s >> 16)


def extended(tables, order, common):
    """Ordinary, best-guess and public continuation controls for one arrangement."""
    oracle = UnknownOracle(tables, target="specimen")
    tab = oracle.table
    slot, = [i for i, (a, b) in enumerate(zip(tables[0].columns, tables[1].columns,
                                            strict=True)) if a != b]
    allowed = tuple(j for j in order if j != slot)
    regular, all_tests = plans(tab.columns, allowed), plans(tab.columns, order)
    potential = sum(s for s in tab.blocks if names(s).bit_count() == 1)

    def split(s, j):
        hit = s & tab.columns[j]
        return s ^ hit, hit

    def legal(s):
        return [j for j in order if 0 < s & tab.columns[j] < s]

    @cache
    def guess(s, h):
        # A surviving name is present on one or both sides. A best guess
        # therefore earns one or two correct worlds in this cell.
        best = (1+int(bool((s & 65535) & (s >> 16))), 0, -1)
        if h:
            for j in legal(s):
                a, b = (guess(q, h-1) for q in split(s, j))
                value = a[0]+b[0], a[1]+b[1]-s.bit_count()
                if value > best[:2]:
                    best = (*value, j)
        return best

    def rate(j):
        # Only an opening heuristic. Give it optimal decisions after that.
        return sum(Fraction((t & potential).bit_count()**2, t.bit_count())
                   for t in split(tab.full, j))

    def tree(first=None):
        actions = [-1]*7

        def follow(s, h, node):
            if h == 0:
                return
            if first is None:
                action = guess(s, h)[2]
            elif h == 3:
                action = first
            else:
                best = oracle.value(h, s)
                if best.neg_cost == 0:
                    return
                prices = oracle.q(h, s)
                action = next(j for j in order if prices[j] == best)
            actions[node] = action
            if action >= 0:
                for bit, t in enumerate(split(s, action)):
                    follow(t, h-1, 2*node+bit+1)

        follow(tab.full, 3, 0)
        return actions

    extra = (all_tests[SHORT.index("replan")], regular[SHORT.index("replan")],
             regular[SHORT.index("dp")], tree(), tree(max(order, key=rate)), tree(common))
    guess_value = guess(tab.full, 3)[0]
    guess.cache_clear()
    forced = tuple(v.solved for v in oracle.q(3))
    return extra, guess_value, forced


def classical(columns, priorities, forced):
    outcomes, trees = [], []
    for i, (xy, priority) in enumerate(zip(columns, priorities, strict=True)):
        order = tuple(map(int, priority))
        tables = tuple(Table(16, tuple(map(int, arm))) for arm in xy)
        stats, actions = baseline(tables, order)
        pooled = forced[i//2].sum(0)
        common = max(order, key=lambda j: pooled[j])
        extra, value, prices = extended(tables, order, common)
        require(tuple(forced[i//2, i % 2]) == prices and max(prices) == stats["specimen"],
                "forced opening discrepancy", i)
        stats.update(guess_count=value, common=prices[common], common_action=common)
        outcomes.append(stats)
        trees.append([*actions, *extra])
    return ({k: np.array([r[k] for r in outcomes], np.int32) for k in outcomes[0]},
            np.array(trees, dtype=np.int8).transpose(1, 0, 2))
