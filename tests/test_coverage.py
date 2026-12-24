"""Compare the row prices with the full family of affordable trees."""

from copy import deepcopy
from functools import cache
from itertools import combinations, product
import json
from random import Random

import pytest

from probefork import Table, coverage, coverage_proof, check_coverage
from probefork.realize import construction, realize, seed


def direct(t, h, hist):
    # Explicit winning sets without any count-based pruning or optimizer.
    words = t.rows()

    @cache
    def all_sets(live, b):
        if len({words[i] for i in live}) == 1:
            return {frozenset(live)}
        wins = {frozenset()}
        if b:
            for j in range(t.m):
                left = tuple(i for i in live if not words[i][j])
                right = tuple(i for i in live if words[i][j])
                if left and right:
                    wins.update(
                        a | b for a, b in product(all_sets(left, b - 1), all_sets(right, b - 1))
                    )
        return wins

    live = tuple(i for i, w in enumerate(words) if all(w[j] == r for j, r in hist))
    budget = h - len(hist)
    wins = all_sets(live, budget)
    value = max(map(len, wins))
    got = coverage(t, h, hist)
    p = coverage_proof(t, h, hist)
    assert p["result"] == got and check_coverage(t, h, json.loads(json.dumps(p)), hist)
    assert got["optimum"] == value and got["remaining"] == budget
    assert tuple(row["row"] for row in got["rows"]) == live
    for row in got["rows"]:
        i = row["row"]
        solve = [value - len(v) for v in wins if i in v]
        miss = [value - len(v) for v in wins if i not in v]
        assert row["solve_loss"] == min(solve, default=None)
        assert row["miss_loss"] == min(miss, default=None)
        assert row["minimum_tests"] == next(
            (b for b in range(budget + 1) if any(i in v for v in all_sets(live, b))), None
        )
        if solve:
            path = row["witness"]
            assert len(path) <= budget and not {j for j, _ in hist}.intersection(path)
            assert {words[q] for q in live if all(words[q][j] == words[i][j] for j in path)} == {
                words[i]
            }
        else:
            assert row["witness"] is None


def test_small_populations():
    for n in range(1, 5):
        for columns in product(range(1 << n), repeat=2):
            for b in range(3):
                direct(Table(n, columns), b, ())


def test_random_transcripts():
    rng = Random(7351)
    for _ in range(70):
        n = rng.randrange(2, 10)
        t = Table(n, tuple(rng.randrange(1 << n) for _ in range(5)))
        i = rng.randrange(n)
        h = rng.randrange(5)
        path = tuple((j, t.read(i, j)) for j in rng.sample(range(t.m), rng.randrange(h + 1)))
        direct(t, h, path)


def test_structural_tie_is_resolvable_as_a_class():
    t = Table(3, (3, 0))
    d = coverage(t, 2, [(0, 1)])
    assert d["optimum"] == 2
    assert all(
        r["status"] == "mandatory" and r["minimum_tests"] == 0 and r["miss_loss"] is None
        for r in d["rows"]
    )
    direct(Table(2, ()), 100, ())


def test_four_outcomes_and_rejection():
    t, _ = seed("information")
    p = coverage_proof(t, 3)
    rows = p["result"]["rows"]
    assert {r["status"] for r in rows} == {"impossible", "mandatory", "optional", "costly"}
    assert rows[5]["solve_loss"] == 1
    assert rows[6]["miss_loss"] == 1
    for key, bad in (
        ("solve_loss", False),
        ("row", True),
        ("status", "optional"),
        ("minimum_tests", 0),
        ("miss_loss", None),
        ("witness", [1, 1]),
    ):
        q = deepcopy(p)
        q["result"]["rows"][6][key] = bad
        assert not check_coverage(t, 3, q)
    f = deepcopy(p)
    f["optimality"]["nodes"].pop(next(iter(f["optimality"]["nodes"])))
    assert not check_coverage(t, 3, f)
    assert not check_coverage(t, 4, p)
    assert not check_coverage(t, 3, p, [(1, 1)])
    assert not check_coverage(t, 3, None)
    assert not check_coverage(t, 3, {"result": []})


@pytest.mark.parametrize(
    "budget,hist",
    [
        (False, ()),
        (0, [(0, 1)]),
        (3, [(1, 0), (1, 0)]),
        (2, [(2, True)]),
        (1, [(0,)]),
        (2, [(8, 0)]),
    ],
)
def test_invalid_transcripts(budget, hist):
    with pytest.raises(ValueError):
        coverage(seed("information")[0], budget, hist)


@pytest.mark.parametrize(
    "name,h,opt",
    [
        ("same-rows", 3, (4, 3)),
        ("ratio", 3, (2, 1)),
        ("different-starts", 3, (3, 4)),
        ("same-rows-seven", 3, (5, 4)),
        ("same-rows-wide", 3, (4, 5)),
        ("same-rows-narrow", 4, (12, 13)),
    ],
)
def test_same_rows(name, h, opt):
    a, b = seed(name)
    f = realize(construction(name), "aperture")
    assert f.left.compile() == a and f.right.compile() == b

    def profile(t, js):
        words = [tuple(w[j] for j in js) for w in t.rows()]
        return tuple(i for i, v in enumerate(words) if words.count(v) == 1)

    for m in range(a.m + 1):
        for js in combinations(range(a.m), m):
            assert profile(a, js) == profile(b, js)
    for k, t in enumerate((a, b)):
        assert coverage(t, h)["optimum"] == opt[k]
