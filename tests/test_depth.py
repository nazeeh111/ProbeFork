"""Sharp opening conflicts, recorded judgments and equal copies of a setting."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import pytest

from probefork import (CanonicalPlanner, DepthChallenge, EnumerationLimit, Family,
                       UnknownEpisode, UnknownOracle, Utility)

ROOT = Path(__file__).resolve().parents[1]


def test_same_prior_and_every_short_diagnosis_count():
    for k in (2, 3):
        design = DepthChallenge(k)
        a, b = (design.tables(i) for i in "AB")
        assert a[0] == b[0]
        assert Counter(a[1].rows()) == Counter(b[1].rows())
        assert a[1] != b[1]
        for subset in combinations(range(design.width), k):
            for readings in product((0, 1), repeat=k):
                history = tuple(zip(subset, readings))
                # Enumerate even impossible histories, which have zero mass.
                live = [{i for i in range(t.n)
                         if all(t.read(i, j) == v for j, v in history)} for t in (*a, b[1])]
                assert len(live[0] | live[1]) == len(live[0] | live[2])
        price = design.prices()
        assert 3*price["shared"] == 2*price["separate"]
        assert price["worlds"] == (2*k+5)*price["loss"]
        for arm in "AB":
            oracle = UnknownOracle(design.tables(arm), target="specimen")
            assert tuple(s.solved for s in oracle.q(k+1)) == price["forced"][arm]
    huge = DepthChallenge(32)
    assert huge.prices()["loss"] == 1 << 33
    with pytest.raises(EnumerationLimit):
        huge.tables("A")
    with pytest.raises(EnumerationLimit):
        huge.families()
    with pytest.raises(ValueError):
        DepthChallenge(1)
    with pytest.raises(ValueError):
        DepthChallenge().tables("bad")


def trial_result(panels, z, row, budget, actor):
    trial = UnknownEpisode(panels, z, row, budget, target="specimen")
    obs = trial.observe()
    while (j := actor.choose(obs.remaining, obs.live)) is not None:
        obs = trial.measure(j)
    report = obs.prove()
    result = trial.submit(report)
    assert result.valid
    return result.reward, result.spent, obs.history, len(report.candidates)


def test_depth_device_readings_and_costs():
    challenge = DepthChallenge()
    for device in ("circuit", "grating"):
        for arm, f in zip("AB", challenge.families(device), strict=True):
            panels = f.left, f.right
            assert tuple(p.compile() for p in panels) == challenge.tables(arm)
            state = UnknownEpisode(panels, 0, 1, 3, target="specimen").observe()
            trial_result(panels, 0, 1, 3, CanonicalPlanner(state, verified=True))


def test_unequal_frequencies_keep_relative_weights():
    left, right = DepthChallenge().tables("A")
    group = (right, left, left)*3
    case = UnknownEpisode(group, 0, 0, 3, target="specimen")
    actor = CanonicalPlanner(case.observe())
    assert actor.factor == 3 and actor.setting_count == 3 and not actor.sign_valid
    with pytest.raises(ValueError, match="unverified rule"):
        CanonicalPlanner(case.observe(), verified=True)
    with pytest.raises(ValueError, match="must agree"):
        actor.choose(3, case.observe().live ^ 1)
    hand = Utility(3, 1, -2)
    exact = CanonicalPlanner(case.observe(), hand, verified=True)
    oracle = UnknownOracle(group, target="specimen")
    for j in range(6):
        trial = UnknownEpisode(group, 1, 1, 3, target="specimen")
        state = trial.measure(j)
        assert exact.choose(2, state.live) == oracle.choose(2, state.live)


def test_remove_duplicates_without_losing_the_original_certificate():
    pair = DepthChallenge().tables("B")
    model = Utility.shipped()
    outcomes = []
    for copies in (1, 2, 4, 16):
        trial = UnknownEpisode(pair*copies, 0, 0, 3, target="specimen")
        actor = CanonicalPlanner(trial.observe(), model)
        assert (actor.factor, actor.setting_count, actor.sign_valid) == (copies, 2, True)
        records = []
        for setting, row in product(range(2), range(pair[0].n)):
            win, cost, history, size = trial_result(pair*copies, setting+2*(copies-1),
                                                    row, 3, actor)
            assert size % copies == 0
            records.append((win, cost, history, size//copies))
        outcomes.append(records)
    assert all(records == outcomes[0] for records in outcomes)


def test_archived_airfoil_case():
    path = ROOT/"examples/recorded/airfoil-uncertain.json"
    f = Family.from_dict(json.loads(path.read_bytes()))
    f.check()
    panels = f.left, f.right
    start = UnknownEpisode(panels, 0, 1, 4, target="specimen").observe()
    model = Utility.shipped()
    for planner, expected in ((model.planner(start), (19, 127)),
                              (model.sign.planner(start), (20, 118))):
        rows = [trial_result(panels, z, row, 4, planner)
                for z, row in product(range(2), range(16))]
        assert (sum(t[0] for t in rows), sum(t[1] for t in rows)) == expected
