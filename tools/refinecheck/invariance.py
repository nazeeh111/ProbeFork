"""Audit the public correction after freezing the independent calculations."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache
import json

import numpy as np

from probefork import CanonicalPlanner, Table, UnknownObservation, Utility
from probefork.core import verify

from .compare import OUT
from .copies import BASE, COPIES, original
from .search import require, roster


def ordering(head):
    """Exact rational ranks for every possible nonempty pair-cell geometry."""
    a, b, c = head.scaled
    eta = 2*b+c
    cells = [(s, n) for n in range(1, 17) for s in range(n, 2*n+1)]
    baseline = [eta + Fraction(a-2*b*n, s) for s, n in cells]
    for d in (1, 2, 3, 4, 16, 1009):
        after = [c + Fraction(a+2*b*(d*s-n), d*s) for s, n in cells]
        require(all(eta+(x-eta)/d == y for x, y in zip(baseline, after, strict=True)),
                "not positive affine")
        require(sorted(range(len(cells)), key=baseline.__getitem__) ==
                sorted(range(len(cells)), key=after.__getitem__), "order drift")
    return len(cells)*6


def view(columns):
    """Stack raw settings with potentially repeated, interleaved prediction words."""
    size = len(columns)
    joint = [sum(x << (16*j) for j, x in enumerate(t))
             for t in zip(*columns, strict=True)]
    return UnknownObservation(Table(size*16, joint), tuple(range(size)), "specimen", (), 3)


def no_split(a, b):
    """Feasibility of eight occupied leaves with one path for each name."""
    @cache
    def solve(cell, h):
        if not h:
            return True
        if cell.bit_count() < 1 << h:
            return False
        for x, y in zip(a, b, strict=True):
            yes = x & cell
            if yes == (y & cell) and 0 < yes < cell:
                if solve(yes, h-1) and solve(cell ^ yes, h-1):
                    return True
        return False

    feasible = solve(65535, 3)
    solve.cache_clear()
    return feasible


def check_tree(obs, model, priority, expected, correct):
    policy = (CanonicalPlanner(obs, model, priority=priority) if correct
              else model.planner(obs, priority=priority))
    copies = len(obs.settings)//2
    if correct:
        require((policy.factor, policy.setting_count) == (copies, 2), "normalization")
    checked = 0

    def rec(node, s, left):
        nonlocal checked
        if not left:
            return
        j = policy.choose(left, s)
        checked += 1
        require((-1 if j is None else j) == expected[node], "public planner", node, copies)
        if j is not None:
            yes = s & obs.table.columns[j]
            require(0 < yes < s, "nonsplitting purchase")
            rec(2*node+1, s ^ yes, left-1)
            rec(2*node+2, yes, left-1)

    rec(0, obs.table.full, 3)
    return checked


def challenge(obs, model):
    """Fail closed on incomplete evidence, inconsistent duplicate masks or wrong goals."""
    require(len(obs.settings) > 2, "need repeated labels")
    canonical = CanonicalPlanner(obs, model, verified=True)
    current = obs
    while (j := canonical.choose(current.remaining, current.live)) is not None:
        bit = obs.table.read(0, j)
        current = replace(current, history=current.history+((j, bit),),
                          remaining=current.remaining-1)
    proof = current.prove()
    require(verify(obs.table, current.history, proof, budget=3), "full certificate")
    missing = replace(proof, candidates=proof.candidates[:-1])
    require(not verify(obs.table, current.history, missing, budget=3), "missing copy")
    for invalid in (lambda: canonical.choose(3, obs.table.full-1),
                    lambda: CanonicalPlanner(replace(obs, target="assisted"), model),
                    lambda: CanonicalPlanner(obs, model, verified=True, priority=range(7))):
        try:
            invalid()
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    return 4


def check():
    heads, _ = roster()
    prior = original(BASE, [m.label for m in heads])
    rank = sum(ordering(p) for p in heads)
    selected = {}
    for d in COPIES:
        with np.load(OUT/f"labels-{d}.npz", allow_pickle=False) as raw:
            order = [raw["roster"].tolist().index(h.label) for h in heads]
            selected[d] = raw["actions"][:, order]
            if d == 16:
                hand = raw["live"][:, order[-1]]
    canonical = raw_steps = feasible = negatives = weighted = 0
    witness = None
    for i, cols in enumerate(prior["columns"]):
        # Rotate over the 49 heads. The deployment receipt checks every head.
        index = i % len(heads)
        model = Utility(*heads[index].weights)
        priority = tuple(map(int, prior["priority"][i]))
        a, b = (tuple(map(int, c)) for c in cols)
        for d in COPIES:
            obs = view((a, b)*d)
            canonical += check_tree(obs, model, priority, selected[1][i, index], True)
            if i < len(heads):
                raw_steps += check_tree(obs, model, priority, selected[d][i, index], False)
            if i < 4 and d > 1:
                negatives += challenge(obs, model)
        if no_split(a, b):
            require(len(set(hand[i])) == 8 and np.array_equal(hand[i, :16], hand[i, 16:]),
                    "finite hand guarantee", i)
            feasible += 1

        # Distinct setting weights must survive cancellation of the global gcd.
        observed = view((a, b, a)*3)
        actor = CanonicalPlanner(observed, model, priority=priority)
        require((actor.factor, actor.setting_count) == (3, 3), "incorrect prior")
        reduced = model.planner(view((a, b, a)), priority=priority)
        expected = reduced.choose(3)
        require(actor.choose(3) == expected, "incorrect first move under uneven multiplicities")
        weighted += 1
        if witness is None and selected[1][i, index, 0] != expected:
            witness = [i, heads[index].label, int(selected[1][i, index, 0]), expected]

    require(witness is not None, "no discriminating unequal-prior example")
    return dict(ranked_cells=rank, canonical_decisions=canonical, raw_decisions=raw_steps,
                arrangements=len(hand), full_no_split=feasible, invalid=negatives,
                weighted_cases=weighted, unequal_prior=witness)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
