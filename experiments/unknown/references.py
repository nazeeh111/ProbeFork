"""Classical experimental policies and tie-robust transfer of assisted optima."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import combinations

from probefork import Oracle, UnknownOracle
from probefork.unknown import TARGETS

from .data import require

RULES = ("priority", "entropy", "edge", "fixed", "last", "rollout", *TARGETS)


@dataclass(frozen=True)
class Transfer:
    assisted: int
    assisted_cost: int
    low: int
    high: int
    cheap_low: int
    cheap_high: int


def transfer(oracle, limit):
    """Range over assisted count maximizers and over the cheapest among them."""
    tab, n = oracle.table, oracle.names

    @cache
    def solve(s, h):
        names = ((s >> n) | (s & ((1 << n)-1))).bit_count()
        x = s.bit_count() if names == 1 else 0
        options = [Transfer(oracle.now(s), 0, x, x, x, x)]
        if h:
            for j in tab.splitters(s):
                pos = s & tab.columns[j]
                a, b = solve(s ^ pos, h-1), solve(pos, h-1)
                options.append(Transfer(
                    a.assisted+b.assisted, s.bit_count()+a.assisted_cost+b.assisted_cost,
                    a.low+b.low, a.high+b.high, a.cheap_low+b.cheap_low,
                    a.cheap_high+b.cheap_high,
                ))
        top = max(v.assisted for v in options)
        wins = [v for v in options if v.assisted == top]
        price = min(v.assisted_cost for v in wins)
        cheap = [v for v in wins if v.assisted_cost == price]
        return Transfer(top, price, min(v.low for v in wins), max(v.high for v in wins),
                        min(v.cheap_low for v in cheap), max(v.cheap_high for v in cheap))

    require(oracle.size == 2 and oracle.target == "assisted", "expected a pair")
    best = solve(tab.full, limit)
    solve.cache_clear()
    return best


def edges(s, n):
    # Each specimen has two latent worlds and hence at most one internal edge.
    size = s.bit_count()
    return size*(size-1)//2 - ((s >> n) & s).bit_count()


def baseline(tables, priority):
    """Produce binary trees in heap order. Stop is -1, also used on empty branches."""
    planners = {goal: UnknownOracle(tables, target=goal) for goal in TARGETS}
    specimen = planners["specimen"]
    tab = specimen.table
    stats = vars(transfer(planners["assisted"], 3)).copy()
    for name, solver in planners.items():
        z = solver.value(3)
        if name == "assisted":
            require((stats[name], stats[name+"_cost"]) == (z.solved, -z.neg_cost),
                    "assisted comparison")
        stats[name] = z.solved
        stats[name+"_cost"] = -z.neg_cost
    known = [Oracle(t, tuple(1 << j for j in range(t.n))).value(3) for t in tables]
    stats.update(known=sum(v.solved for v in known), known_cost=-sum(v.neg_cost for v in known),
                 full_specimen=sum(specimen.now(s) for s in tab.blocks))
    require(stats["known"] >= stats["assisted"] >= stats["specimen"] >= stats["high"]
            >= stats["cheap_high"] >= stats["cheap_low"] >= stats["low"], "decision bounds")
    order = tuple(map(int, priority))

    @cache
    def split(s, j):
        positive = tab.columns[j] & s
        return s ^ positive, positive

    @cache
    def legal(s):
        return tuple(j for j in order if 0 < s & tab.columns[j] < s)

    @cache
    def entropy(s):
        return max(legal(s), key=lambda j: min(x.bit_count() for x in split(s, j)))

    @cache
    def greedy(s, left):
        if not left or not legal(s):
            return specimen.now(s)
        return sum(greedy(x, left-1) for x in split(s, entropy(s)))

    def once(batch):
        parts = [tab.full]
        for j in batch:
            parts = [x for s in parts for x in split(s, j) if x]
        return sum(map(specimen.now, parts))

    fixed = max(combinations(order, 3), key=once)

    def choose(rule, s, left):
        valid = legal(s)
        if not valid:
            return -1
        if rule == "priority":
            return valid[0]
        if rule == "fixed":
            return next((j for j in fixed if j in valid), -1)
        if rule == "entropy" or (rule == "last" and left > 1):
            return entropy(s)
        if rule == "edge":
            return min(valid, key=lambda j: sum(x.bit_count()*edges(x, specimen.names)
                                                for x in split(s, j)))
        if rule == "rollout":
            return max(valid, key=lambda j: sum(greedy(x, left-1) for x in split(s, j)))
        solver = planners["specimen" if rule == "last" else rule]
        optimum = solver.value(left, s)
        if optimum.neg_cost == 0:
            return -1
        q = solver.q(left, s)
        return next(j for j in valid if q[j] == optimum)

    def tree(rule):
        heap = [-1]*7

        def visit(s, level, node):
            if not level:
                return
            heap[node] = j = choose(rule, s, level)
            if j >= 0:
                for bit, x in enumerate(split(s, j)):
                    visit(x, level-1, 2*node+1+bit)
        visit(tab.full, 3, 0)
        return heap

    actions = [tree(rule) for rule in RULES]
    stats["fixed"] = once(fixed)
    return stats, actions
