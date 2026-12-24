"""Adversarial tests of observation, report and oracle semantics."""

import copy
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import pytest

from probefork import (
    Episode,
    Family,
    Oracle,
    Panel,
    Report,
    Table,
    blind_regret,
    draw,
    generate,
    prove,
    upgrade,
    verify,
)
from probefork.hierarchy import diffraction, parity_circuit
from probefork.policies import Planner
from probefork.certificates import check_optimum

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MUX = Family.from_dict(json.loads((EXAMPLES / "circuit/mux.json").read_text()))


def test_lucky_guesses_have_no_credit():
    # The true candidate is 0. Naming the correct one on reset is invalid.
    driver = Episode(MUX.left, 0, 3)
    result = driver.submit(Report("identified", (0,)))
    assert (result.valid, result.unjustified, result.reward) == (False, True, -1)
    with pytest.raises(RuntimeError):
        driver.submit(Report("identified", (0,)))
    with pytest.raises(RuntimeError):
        driver.measure(1)


def test_full_class_required_and_only_permitted_answers_count():
    t = Table(5, (0b01100, 0b10000))
    assert t.blocks == (3, 12, 16)
    assert t.limits() == dict(map=0.6, unique=0.2, entropy_bits=0.8)
    h = ((0, 0), (1, 0))
    r = prove(t, h)
    assert r == Report("ambiguous", (0, 1)) and verify(t, h, r, budget=2)
    assert verify(t, h, replace(r, candidates=(1, 0)), budget=2)
    assert not verify(t, (), r, budget=2)
    for bad in ((1,), (0,), (0, 1, 2), (0, 0, 1), (-1, 1), (0, 1.0), (False, True)):
        assert not verify(t, h, replace(r, candidates=bad), budget=2)
    for verdict in ("identified", "unresolved", "unknown", "AMBIGUOUS", None):
        assert not verify(t, h, replace(r, verdict=verdict), budget=2)
    assert not verify(t, h, replace(r, separator=1), budget=2)
    assert not verify(t, h, r, budget=1)
    assert not verify(t, h, r, budget=True)


def test_budget_is_distinct_from_impossibility():
    t = Table(3, (1, 2))
    h = ((0, 0),)
    assert prove(t, h) == Report("unresolved", (1, 2), 1)
    assert verify(t, h, prove(t, h), budget=1)
    assert not verify(t, h, Report("unresolved", (1, 2), 0), budget=1)
    assert not verify(t, h, Report("ambiguous", (1, 2)), budget=1)
    assert not verify(t, h, Report("identified", (1,)), budget=1)
    assert Oracle(t).value(1).solved == 1
    assert Oracle(t).best_guesses(1) == 2
    assert Oracle(t).minimum_depth() == 2
    assert Oracle(Table(2, (0,)), (1, 2)).minimum_depth() is None
    result = Episode(MUX.left, 1, 0)
    assert result.submit(prove(result.observe().table, ())).reward == 0


@pytest.mark.parametrize(
    "history",
    [
        ((0, 1), (0, 0)),
        ((0, 1), (0, 1)),
        ((0, 1), (1, 1)),
        ((0, -1),),
        ((2, 0),),
        ((-1, 0),),
        ((True, 0),),
        ((0, False),),
        ((0, 0.0),),
        ((0, 1, 1),),
        (None,),
    ],
)
def test_fabricated_or_malformed_observations_fail_closed(history):
    assert not verify(Table(3, (1, 2)), history, Report("identified", (0,)), budget=4)


def test_mutation_repetition_and_invalid_charges():
    panel = MUX.left
    driver = Episode(panel, 3, 1)
    paper = driver.observe()
    panel.as_dict()["invert"].clear()
    object.__setattr__(paper.table, "columns", ())
    assert driver.observe().table == panel.compile()
    for invalid in (-1, False, True, None, 0.0, panel.compile().m):
        with pytest.raises(ValueError):
            driver.measure(invalid)
        assert driver.observe().remaining == 1
    driver.measure(1)
    with pytest.raises(ValueError):
        driver.measure(0)
    assert driver.observe().remaining == 0
    driver = Episode(panel, 3, 2)
    driver.measure(0)
    with pytest.raises(ValueError):
        driver.measure(0)
    assert driver.observe().remaining == 1


def test_observation_contains_no_identity():
    p = MUX.right
    episodes = [Episode(p, h, 3) for h in range(12)]
    assert len({e.observe() for e in episodes}) == 1
    for j in (0, 1, 2):
        for e in episodes:
            e.measure(j)
        groups = {}
        for e in episodes:
            obs = e.observe()
            assert obs == groups.setdefault(obs.history, obs)
            assert set(obs.__dict__) == {"history", "remaining", "table"}
    with pytest.raises(ValueError):
        Panel.from_dict(dict(p.as_dict(), truth=2))


def test_proof_rejects_tampering_on_and_off_path():
    t = MUX.left.compile()
    proof = Oracle(t).proof(3)
    assert check_optimum(t, 3, proof)
    assert not check_optimum(t, 4, proof)
    assert not check_optimum(MUX.right.compile(), 3, proof)
    assert not check_optimum(t, 3, proof, (t.full,))
    for key in list(proof["nodes"])[::11]:
        for i in (0, 1):
            dirty = copy.deepcopy(proof)
            dirty["nodes"][key][i] += 1
            assert not check_optimum(t, 3, dirty)
    dirty = copy.deepcopy(proof)
    del dirty["nodes"][list(proof["nodes"])[-1]]
    assert not check_optimum(t, 3, dirty)
    dirty = copy.deepcopy(proof)
    dirty["nodes"]["extra"] = [0, 0]
    assert not check_optimum(t, 3, dirty)
    dirty = copy.deepcopy(proof)
    dirty["nodes"][list(proof["nodes"])[1]][0] = False
    assert not check_optimum(t, 3, dirty)


def test_published_witnesses():
    MUX.check()
    assert blind_regret(MUX.left.compile(), MUX.right.compile(), 3) == Fraction(1, 24)
    for n in (10, 16):
        a, b = diffraction(n), parity_circuit(n)
        for f in (a, b):
            f.check()
            assert f == Family.from_dict(f.as_dict())
        for arm in ("base", "left", "right", "control"):
            assert getattr(a, arm).compile() == getattr(b, arm).compile()
    assert blind_regret(a.left.compile(), a.right.compile(), 3) == Fraction(1, 32)


def test_timing_bound_is_attained():
    t = Table(4, (12, 2, 8))
    assert upgrade(t, 2, 2) == dict(
        old=4, new=4, split=2, first=2, never=2, timing=2, immediate=0, burden=2
    )


def test_small_universe_upgrade_inequalities():
    # All choices of distinct nontrivial probes on four rows, up to polarity.
    for width in range(1, 5):
        for subset in combinations(range(1, 8), width):
            t = Table(4, subset)
            for slot in range(width):
                old = Table(4, subset[:slot] + subset[slot + 1 :])
                for b in range(1, width + 1):
                    u = upgrade(t, slot, b)
                    assert u["old"] - u["never"] == u["burden"] <= u["split"]
                    assert u["new"] >= u["first"] >= Oracle(old).value(b - 1).solved
                    assert u["new"] >= u["never"]
                    assert u["timing"] <= 2 and u["new"] <= u["first"] + u["never"]
                    assert u["new"] - u["old"] == u["timing"] + u["immediate"] - u["burden"]
                    assert Oracle(t).best_guesses(b) >= Oracle(old).best_guesses(b)


@pytest.mark.parametrize("domain", ["circuit", "optics"])
@pytest.mark.parametrize("mode", ["train", "mechanism", "structure"])
def test_generators_roundtrip_and_invariance(domain, mode):
    f = generate(211, domain=domain, mode=mode, n=16, m=6)
    f.check()
    assert f == generate(211, domain=domain, mode=mode, n=16, m=6)
    p = draw(212, domain=domain, mode=mode, n=16, m=6, extra=True)
    t = p.compile()
    assert t.n == 16 and t.m == 7
    data = p.as_dict()
    data["invert"] = [1 - x for x in data["invert"]]
    data["hypotheses"].reverse()
    data["probes"].reverse()
    data["invert"].reverse()
    changed = Panel.from_dict(data).compile()
    assert Oracle(t).value(3) == Oracle(changed).value(3)
    assert len(t.blocks) == len(changed.blocks)


def test_all_policies_in_use():
    panel = MUX.left
    table = panel.compile()
    for name in Planner.methods:
        action = Planner(table, name, 3)
        count = 0
        for i in range(table.n):
            driver = Episode(panel, i, 3)
            while True:
                j = action(driver.observe())
                if isinstance(j, Report):
                    result = driver.submit(j)
                    assert result.valid and result.spent <= 3
                    count += result.reward
                    break
                driver.measure(j)
        assert count <= 8
        if name == "oracle":
            assert count == 8
        if name == "fixed":
            assert count == Oracle(table).fixed(3)[0]
