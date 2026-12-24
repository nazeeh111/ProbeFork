"""Check the weighted optimizer against literal replication and independent evidence."""

from copy import deepcopy
from itertools import product
import json
from random import Random

import pytest

from probefork import Oracle, Retention, Table, check_optimum, check_retention, generate, indices
from probefork.core import partition


def expand(t, weights):
    names = [i for i, w in enumerate(weights) for _ in range(w)]
    return Table(
        len(names), tuple(sum(t.read(i, j) << k for k, i in enumerate(names)) for j in range(t.m))
    )


def guesses(t, w, budget):
    def best(rows, h):
        score = max(w[i] for i in rows)
        if not h:
            return score
        for j in range(t.m):
            parts = [[i for i in rows if t.read(i, j) == b] for b in (0, 1)]
            if all(parts):
                score = max(score, sum(best(part, h - 1) for part in parts))
        return score

    return best(list(range(t.n)), budget)


@pytest.mark.parametrize("domain", ["circuit", "optics", "airfoil", "iras"])
def test_integer_prior_and_real_panels(domain):
    rng = Random(831)
    fam = generate(17, domain=domain)
    for panel in (fam.left, fam.right, fam.control, fam.base):
        t = panel.compile()
        w = tuple(rng.randint(1, 6) for _ in range(t.n))
        o = Oracle(t, weights=w)
        other = Oracle(expand(t, w))
        for b in (0, 1, 2, 3):
            assert o.value(b) == other.value(b)
            assert o.choose(b) == other.choose(b)
            assert o.fixed(b) == other.fixed(b)
            cert = json.loads(json.dumps(o.proof(b)))
            assert check_optimum(t, b, cert, weights=w)
            assert not check_optimum(t, b, cert)
            assert not check_optimum(t, b, cert, weights=tuple(x + 1 for x in w))
            if b:
                assert o.q(b) == other.q(b)
        assert o.best_guesses(3) == guesses(t, w, 3)


def test_coverage_equals_old_priority_rule():
    for cols in product(range(8), repeat=2):
        t = Table(3, cols)
        for protected in range(8):
            for first in ("keep", "total"):
                w = [
                    1 + 4 * (i in indices(protected))
                    if first == "keep"
                    else 4 + (i in indices(protected))
                    for i in range(t.n)
                ]
                prior = Oracle(expand(t, w))
                new = Retention(t, indices(protected), first=first)
                for b in range(3):
                    v = new.value(b)
                    assert prior.value(b).solved == (
                        v.solved + 4 * v.kept if first == "keep" else 4 * v.solved + v.kept
                    )
                    assert new.choose(t.full, b) == prior.choose(b)


@pytest.mark.parametrize("n", [118, 119, 120, 128, 256])
def test_large_retention_file(n):
    # Expansion used to exceed Python's decimal digit limit beyond 119.
    t = Table(n, (1,))
    proof = Retention(t, [0], first="total").proof(1)
    data = json.dumps(proof)
    assert len(data) < 2500
    assert check_retention(t, 1, [0], json.loads(data), first="total")
    modified = deepcopy(proof)
    modified["certificate"]["weights"][1] += 1
    assert not check_retention(t, 1, [0], modified, first="total")


def test_oversized_weights_and_mask_strings():
    t = Table(15000, (1 << 14999,))
    o = Oracle(t)
    proof = json.loads(json.dumps(o.proof(1)))
    assert check_optimum(t, 1, proof)
    assert proof["columns"][0].startswith("0x")
    for fake in (hex(1 << 14999).upper(), hex(1 << 14999) + " ", "0x1", None, True):
        bad = deepcopy(proof)
        bad["columns"][0] = fake
        assert not check_optimum(t, 1, bad)
    w = (1 << 15000, 2, 1)
    t = Table(3, (1, 2))
    prior = Oracle(t, weights=w)
    proof = json.loads(json.dumps(prior.proof(1)))
    assert check_optimum(t, 1, proof, weights=w)
    assert prior.value(1).solved == w[0]
    assert prior.choose(1) == 0


def test_nonuniform_external_goal_and_bad_weights():
    t = Table(4, (9, 5))
    goals = partition(t.n, t.columns[:1])
    o = Oracle(t, goals, weights=(1, 2, 3, 4))
    proof = o.proof(1)
    assert check_optimum(t, 1, proof, goals, weights=(1, 2, 3, 4))
    assert not check_optimum(t, 1, proof, weights=(1, 2, 3, 4))
    for w in [(), (1, 2, 3, 0), (1, 1, -1, 4), (1, 1, True, 2), (1, 2, 3.0, 4)]:
        with pytest.raises(ValueError):
            Oracle(t, weights=w)
        assert not check_optimum(t, 1, proof, goals, weights=w)
