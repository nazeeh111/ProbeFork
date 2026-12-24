"""Independent small conditional trees and complete integration over action ties."""

from fractions import Fraction
from functools import cache
from math import comb
from random import Random

import pytest

np = pytest.importorskip("numpy")

from experiments.scale.decisions import decide, denominators, values  # noqa: E402
from experiments.scale.graph import CASES, BUDGET, PREFIX, graph  # noqa: E402
from probefork import Mixture, Oracle, Table  # noqa: E402


def test_prefix_mass_and_residual_table():
    for boundary in ("union", "distance"):
        for arm in ("left", "right"):
            group = [c for c in CASES if c.boundary == boundary and c.arm == arm]
            assert sum(c.multiplicity for c in group) == 1 << PREFIX
            assert sorted(w for c in group for w in c.q) == list(range(PREFIX + 1))
            sizes = {c.threshold: c.menu().n for c in group}
            expected = Mixture(34, arm, compact=boundary == "union")
            count = sum(comb(PREFIX, w) * sizes[max(-1, min(4, 16 - w))] for w in range(30))
            assert count == expected.n
            assert sizes[-1] == 48 and sizes[4] == 240


def synthetic():
    rows = Random(8124).sample(range(512), 14)
    return Table(len(rows), tuple(
        sum(((w >> j) & 1) << i for i, w in enumerate(rows))
        for j in range(9)
    ))


def recursive(table, h, selector):
    oracle = Oracle(table)

    @cache
    def visit(s, left):
        if s.bit_count() == 1 or not left:
            return (Fraction(s.bit_count() == 1), Fraction(), Fraction(), Fraction())
        tests = selector(s, left)
        if not tests:
            assert oracle.value(left, s).solved == 0
            return (Fraction(),) * 4
        totals = [Fraction()] * 4
        scores = oracle.q(left, s)
        for j in tests:
            a = table.columns[j] & s
            assert 0 < a < s
            for target in (a, s ^ a):
                child = visit(target, left - 1)
                for i in range(3):
                    totals[i] += child[i]
            totals[1] += s.bit_count()
            totals[2] += s.bit_count() * (len(tests) > 1)
            totals[3] += scores[j].solved
        return tuple(v / len(tests) for v in totals)

    return visit(table.full, h)


@pytest.mark.parametrize("h", (1, 3, BUDGET))
def test_direct_ties_and_rollouts_against_fraction_recursion(h):
    t, bank = synthetic(), {}
    g = graph(t, bank, h)
    scores = np.zeros((2, len(bank)), np.float32)
    scores[0] = np.random.default_rng(804).integers(-2, 2, size=len(bank))
    scores[1] = 1.5e-6 * scores[0]  # all round to zero
    out = decide(g, scores, ["step", "flat"], block=1)
    assert out["unit"] == denominators(h)[h]
    assert out["names"].tolist()[4] == "rollout:entropy"
    assert np.array_equal(out["actions"][1], out["actions"][6])
    idx = {
        (int.from_bytes(live.tobytes(), "little"), int(k)): i
        for i, (live, k) in enumerate(zip(g["live"], g["h"], strict=True))
    }
    for name, mask, totals in zip(out["names"],out["actions"], out["totals"], strict=True):
        def rule(s, left):
            return [j for j in range(t.m) if int(mask[idx[s, left]]) >> j & 1]

        ref = recursive(t, h, rule)
        assert list(totals) == [x * int(out["unit"]) for x in ref], name
        if name in ("flat", "step"):
            for (s, left), i in idx.items():
                if s.bit_count() == 1 or left == 0:
                    continue
                raw = {j: round(float(scores[int(name == "flat"), g["features"][i, j]]), 5)
                       for j in t.splitters(s)}
                assert rule(s, left) == [j for j in raw if raw[j] == max(raw.values())]
        if name.startswith("rollout:"):
            base = out["actions"][out["names"].tolist().index(name[len("rollout:"):])]

            @cache
            def expectation(s, left):
                if s.bit_count() < 2 or left == 0:
                    return Fraction(s.bit_count() == 1)
                selected = [j for j in range(9) if int(base[idx[s, left]]) >> j & 1]
                return sum(expected_after(s, left, j) for j in selected) / len(selected)

            def expected_after(s, left, j):
                a = s & t.columns[j]
                return expectation(a, left - 1) + expectation(s ^ a, left - 1)

            for (s, left) in idx:
                if s.bit_count() == 1 or left == 0:
                    continue
                q = {j: expected_after(s, left, j) for j in t.splitters(s)}
                assert rule(s, left) == [j for j in q if q[j] == max(q.values())]


def test_illegal_choices_and_logits():
    bank = {}
    g = graph(synthetic(), bank)
    scores = np.full((1, len(bank)), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="logits"):
        decide(g, scores, ["bad"])
    # Force a repeated, hence uninformative, query.
    mask = np.zeros((1, len(g["size"])), np.uint16)
    node, j = next((i, j) for i, row in enumerate(g["features"])
                   if g["size"][i] > 1 and g["h"][i] > 0 for j in range(9) if row[j] < 0)
    mask[0, node] = 1 << j
    with pytest.raises(ValueError, match="non-informative"):
        values(g, np.zeros_like(g["features"]), mask)
