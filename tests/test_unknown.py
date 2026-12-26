"""Test information access, role-specific proof obligations and physical replay."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from probefork import (BatchMargins, Report, Table, UnknownEpisode, UnknownOracle,
                       UnknownObservation, label_groups, label_panels, label_tables, verify)
from probefork.unknown import TARGETS
from tools.optical_replay import replay
from tools.verilog_replay import _simulate

ROOT = Path(__file__).resolve().parents[1]
RATES = {
    "assisted": (Fraction(1, 2), Fraction(5, 6), 1, 1),
    "specimen": (Fraction(1, 2), Fraction(1, 2), Fraction(2, 3), 1),
    "joint": (Fraction(1, 4), Fraction(1, 2), Fraction(2, 3), 1),
}


def run(tables, setting, row, h, group, target, oracle):
    experiment = UnknownEpisode(tables, setting, row, h, allowed=group, target=target)
    obs = experiment.observe()
    while True:
        assert obs.table == oracle.table and (setting, row) in obs.worlds()
        test = oracle.choose(obs.remaining, obs.live)
        if test is None:
            break
        assert test in obs.available
        obs = experiment.measure(test)
    proof = obs.prove()
    assert verify(obs.table, obs.history, proof, budget=h)
    return obs, experiment.submit(proof)


@pytest.mark.parametrize("h", (3, 4, 5))
def test_reader_frontier_all_settings(h):
    tables = label_tables(h)
    n = 6 << h
    for r in range(h-1):
        assert len({BatchMargins.collect(t, h, resolution=r)[0] for t in tables}) == 1
    for j in range(h+3):
        assert (len({t.columns[j] for t in tables}) > 1) == (j == h-2)
    for target in TARGETS:
        for bits, rate in enumerate(RATES[target]):
            solved = spent = got = actual_cost = 0
            for group in label_groups(bits):
                oracle = UnknownOracle(tuple(tables[s] for s in group), target=target)
                exact = oracle.value(h)
                solved += exact.solved
                spent -= exact.neg_cost
                for setting in group:
                    for row in range(1 << h):
                        obs, result = run(tables, setting, row, h, group, target, oracle)
                        assert result.valid and not result.unjustified
                        if target == "joint" and result.reward:
                            assert obs.prove().verdict != "unresolved"
                        if target == "specimen" and result.reward:
                            assert obs.specimens() == (row,)
                        got += result.reward
                        actual_cost += result.spent
            assert Fraction(solved, n) == rate and solved == got and spent == actual_cost


def test_blind_transfer_on_same_paths():
    tables = label_tables()
    solved = defaultdict(int)
    for group in label_groups(1):
        solver = UnknownOracle(tuple(tables[s] for s in group), target="assisted")
        for setting in group:
            for row in range(8):
                histories = []
                for target in TARGETS:
                    obs, result = run(tables, setting, row, 3, group, target, solver)
                    histories.append(obs.history)
                    solved[target] += result.reward
                assert len(set(histories)) == 1
    assert solved == {"assisted": 40, "specimen": 20, "joint": 20}


def test_physical_models_and_hidden_access():
    for device in ("grating", "circuit"):
        panels = label_panels(3, device=device)
        assert tuple(p.compile() for p in panels) == label_tables()
        if device == "grating":
            for p in panels:
                assert tuple(map(tuple, replay(p.as_dict()))) == p.compile().rows()
        for i, j in combinations(range(6), 2):
            x, y = [panels[k].as_dict() for k in (i, j)]
            assert x["probes"].pop(1) != y["probes"].pop(1)
            assert x == y
        ep = UnknownEpisode(panels, 1, 3, 3)
        initial = ep.observe()
        assert initial == UnknownEpisode(panels, 5, 1, 3).observe()
        public = UnknownOracle.from_observation(initial)
        choice = public.choose(3)
        obs = ep.measure(choice)
        assert obs.history == ((choice, panels[1].read(3, choice)),)
        with pytest.raises(ValueError):
            ep.measure(choice)
        # Disclosed copies cannot overwrite the referee's prediction table.
        object.__setattr__(initial.table, "columns", (0,))
        assert ep.observe().table.m == 6
        bad = ep.submit(Report("identified", (11,)))
        assert not bad.valid and bad.unjustified and bad.reward == -1
        with pytest.raises(RuntimeError):
            ep.submit(obs.prove())
        with pytest.raises(RuntimeError):
            ep.measure(0)


@pytest.mark.skipif(not all(shutil.which(s) for s in ("iverilog", "vvp")), reason="needs Icarus")
def test_unknown_device_verilog():
    panels = label_panels(4)
    assert [tuple(map(tuple, v)) for v in _simulate([p.as_dict() for p in panels])] == [
        t.rows() for t in label_tables(4)]


def test_scope_of_certification_and_irreducible_uncertainty():
    # Repeated names and repeated words are different. At test 0 = 0, the
    # specimen is certain but the setting still predicts different test 1.
    menus = Table(2, (2, 0)), Table(2, (2, 1))
    for target, expected in zip(TARGETS, (1, 1, 0), strict=True):
        game = UnknownEpisode(menus, 0, 0, 1, target=target)
        obs = game.measure(0)
        assert obs.prove() == Report("unresolved", (0, 2), 1)
        assert obs.specimens() == (0,)
        assert obs.identifiables() == (0,)
        assert game.submit(obs.prove()).reward == expected

    # Two interchangeable names across the two settings.
    menus = Table(2, (2,)), Table(2, (1,))
    for target, expected in zip(TARGETS, (1, 0, 1), strict=True):
        game = UnknownEpisode(menus, 0, 0, 1, target=target)
        assert game.observe().identifiables() == ()
        obs = game.measure(0)
        assert obs.prove() == Report("ambiguous", (0, 3))
        assert obs.specimens() == (0, 1)
        assert game.submit(obs.prove()).reward == expected
        cheated = UnknownEpisode(menus, 0, 0, 1, target=target)
        cheated.measure(0)
        assert cheated.submit(Report("identified", (0,))).reward == -1


def test_invalid_readout_contract():
    ts = label_tables()
    for group in ((1, 0), (0, 0), (), (2,), (0, False), (0, 6)):
        with pytest.raises(ValueError):
            UnknownEpisode(ts, 0, 0, 3, allowed=group)
    for b in (False, -1, 4):
        with pytest.raises(ValueError):
            label_groups(b)
    with pytest.raises(ValueError):
        UnknownOracle((ts[0], Table(1, (1,))))
    for h in (1, 2, 82, 3.0):
        with pytest.raises(ValueError):
            label_tables(h)
    with pytest.raises(ValueError):
        UnknownOracle(ts, target="private")
    with pytest.raises(ValueError):
        UnknownOracle(ts).choose(2, 0)
    with pytest.raises(ValueError):
        UnknownOracle.from_observation(UnknownObservation(ts[0], (0, 1, 2), "joint", (), 2))

def test_cli_exposes_exact_counterexample():
    run = subprocess.run(
        [sys.executable, "-BS", "-m", "probefork", "unknown", "--device", "grating",
         "--plan", "assisted", "--target", "specimen", "--row", "2"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    data = json.loads(run.stdout)
    assert data["compatible_worlds"] == [[0, 2], [1, 4], [3, 6]]
    assert data["report"]["separator"] == 3 and data["result"]["reward"] == 0
    assert data["totals"] == {"assisted": {"solved": 40, "cost": 144},
                              "specimen": {"solved": 24, "cost": 108},
                              "joint": {"solved": 24, "cost": 120}}


@pytest.mark.parametrize("track", ["select", "submit"])
def test_unknown_registry_and_real_generators(track):
    gym = pytest.importorskip("gymnasium")
    import probefork.gym
    from gymnasium.utils.env_checker import check_env
    from probefork.unknown_gym import action, observation

    assert probefork.gym
    for problem in ("labels", "generated"):
        env = gym.make("ProbeFork-Unknown-v0", problem=problem, bits=1, track=track,
                       target="joint", render_mode="ansi")
        check_env(env.unwrapped)
        data, _ = env.reset(seed=307)
        blank = observation(data)
        exact = UnknownOracle.from_observation(blank)
        while True:
            obs = observation(data)
            test = exact.choose(obs.remaining, obs.live)
            if track == "submit":
                step = action(data, test)
            else:
                step = obs.table.m if test is None else test
                assert env.unwrapped.action_masks()[step]
            data, reward, done, cut, info = env.step(step)
            assert not cut and env.observation_space.contains(data)
            if done:
                assert reward in (0, 1) and info["valid"]
                break
            assert reward == 0 and not info
        env.close()


def test_no_group_or_mask_leakage():
    import_or_skip = pytest.importorskip
    import_or_skip("gymnasium")
    from probefork.unknown_gym import UnknownEnv, action, observation

    for target in TARGETS:
        select = UnknownEnv(target=target)
        seen = {}
        for start in range(20):
            data, _ = select.reset(seed=start)
            state = observation(data)
            assert state.settings == tuple(range(6))
            for j in (1, 2):
                assert tuple(select.action_masks()) == tuple(
                    k in state.available or k == 6 for k in range(7)
                )
                obs, reward, end, _, info = select.step(j)
                assert (reward, end, info) == (0, False, {})
                state = observation(obs)
                assert seen.setdefault(state.history, state) == state
            _, score, end, _, info = select.step(2)
            assert score == -1 and end and not info["valid"]
        submit = UnknownEnv(track="submit", bits=1, target=target)
        data, _ = submit.reset(seed=11)
        proof = action(data)
        forbidden = next(i for i, possible in enumerate(data["possible"]) if not possible)
        proof[1+8*forbidden] = 1
        _, score, done, _, info = submit.step(proof)
        assert score == -1 and done and not info["valid"]
        with pytest.raises(RuntimeError):
            submit.step(proof)
