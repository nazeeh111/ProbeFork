"""Enumerate small decision trees and test proof checking for both priorities."""

from copy import deepcopy
from itertools import product
from random import Random

import pytest

from probefork import (
    Table,
    Oracle,
    PreservingRollout,
    Retention,
    Rollout,
    check_retention,
    generate,
    indices,
)
from probefork.policies import Planner
from probefork.realize import seed
from tools.check_rows import winning_sets


def winners(t, b, policy):
    def tree(mask, h):
        if not t.splitters(mask):
            return mask
        if h == 0:
            return 0
        action = policy(mask, h)
        if action is None:
            return 0
        assert action in t.splitters(mask)
        part = mask & t.columns[action]
        return tree(part, h - 1) | tree(mask ^ part, h - 1)

    return tree(t.full, b)


def exercise(t, b, target):
    ordered = indices(target)
    wins = winning_sets(t, b)
    points = {(x.bit_count(), (x & target).bit_count()) for x in wins}
    for first in ("keep", "total"):
        model = Retention(t, ordered, first=first)
        point = model.value(b)
        assert (point.solved, point.kept) == max(
            points, key=lambda x: x if first == "total" else x[::-1]
        )
        w = winners(t, b, model.choose)
        assert (
            w in wins and w.bit_count() == point.solved and (w & target).bit_count() == point.kept
        )
        assert check_retention(t, b, ordered, model.proof(b), first=first)


def test_exhaustive_small():
    for n in range(1, 4):
        for cols in product(range(1 << n), repeat=2):
            t = Table(n, cols)
            for b in range(3):
                for target in range(t.full + 1):
                    exercise(t, b, target)


def test_regressions_and_hard_limits():
    rng = Random(2801)
    changed = 0
    for i in range(100):
        n = rng.randint(4, 13)
        t = Table(n, tuple(rng.randrange(1 << n) for _ in range(6)))
        b = i % 3 + 1

        def lowest(mask, h):
            return min(t.splitters(mask))

        base = winners(t, b, lowest)
        safe = PreservingRollout(t, lowest)
        assert safe.incumbent(b) == indices(base)
        got = winners(t, b, safe.choose)
        assert not base & ~got
        changed += got != base
        best = Retention(t, indices(base)).value(b)
        assert best.kept == base.bit_count()
        assert got.bit_count() <= best.solved
        other = Retention(t, indices(base), first="total").value(b)
        assert other.solved == Oracle(t).value(b).solved
        assert (other.kept == base.bit_count()) == (best.solved == other.solved)
    assert changed > 0


def test_pricing_named_diagnosis():
    # The complete response law is identical. A swap at one old doubleton
    # changes whether an optimal tree has to solve the protected case.
    for e, safe, joint in ((330, 6, 0), (329, 7, 1)):
        t = Table(10, (400, 896, 540, 992, e))
        exercise(t, 3, 1)
        assert Retention(t, [0]).value(3).solved == safe
        top = Retention(t, [0], first="total").value(3)
        assert top.solved == 7 and top.kept == joint


def test_non_additivity_and_alignment():
    for k, t in enumerate(seed("same-rows")):
        cases = (12, 13, 18)
        assert Retention(t, cases).value(3).solved == 3
        assert Retention(t, cases, first="total").value(3).kept == 2 + k
        exercise(t, 3, sum(1 << i for i in cases))


def test_forged_claims():
    a, b = seed("same-rows")
    cases = [12, 13, 18]
    p = Retention(a, cases).proof(3)
    assert check_retention(a, 3, cases, p)
    assert not check_retention(b, 3, cases, p)
    assert not check_retention(a, 3, cases, p, first="total")
    assert not check_retention(a, 3, [12, 13], p)
    assert not check_retention(a, 2, cases, p)
    for change in ({"cases": [13, 12, 18]}, {"solved": 4}, {"kept": True}, {"other": 1}):
        assert not check_retention(a, 3, cases, dict(p, **change))
    bad = deepcopy(p)
    bad["certificate"]["nodes"].popitem()
    assert not check_retention(a, 3, cases, bad)
    for case in ([True], [12, 12], [22], [-1]):
        with pytest.raises(ValueError):
            Retention(a, case)


def test_early_stop_or_bad_choice():
    t, _ = seed("same-rows")
    agent = PreservingRollout(t, lambda live, h: None)
    assert agent.incumbent(3) == ()
    assert agent.choose(t.full, 3) is not None
    wrong = PreservingRollout(t, lambda live, h: False)
    with pytest.raises(ValueError):
        wrong.choose(t.full, 1)
    with pytest.raises(ValueError):
        agent.incumbent(-1)


@pytest.mark.parametrize("domain", ["circuit", "optics", "airfoil", "iras"])
def test_real_menus(domain):
    family = generate(17, domain=domain, n=16, m=6)
    for p in (family.left, family.right):
        t = p.compile()
        base = Planner(t, "learned", 3)
        safe = Planner(t, "preserve", 3)
        step = Rollout(t, base.choose)
        x = winners(t, 3, base.choose)
        y = winners(t, 3, safe.choose)
        z = winners(t, 3, step.choose)
        assert not x & ~y
        assert x.bit_count() <= z.bit_count()
        assert y.bit_count() <= Retention(t, indices(x)).value(3).solved
