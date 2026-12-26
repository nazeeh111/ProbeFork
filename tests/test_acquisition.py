"""Exercise the portable planner and the hidden-setting Gymnasium interface."""

import json
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest

from probefork import (Placement, UnknownEpisode, UnknownOracle, Utility, generate_placement,
                       label_tables)
from probefork.generate import Family

ROOT = Path(__file__).resolve().parents[1]


def test_portable_planning_and_invalid_inputs():
    p = generate_placement(124000022, attempts=1)
    assert isinstance(p, Placement)
    value = Utility(3, 1, -2)
    assert value.sign.limit() is None
    for arms in p.arrangements():
        tabs = tuple(x.compile() for x in arms)
        state = UnknownEpisode(tabs, 0, 0, 3, target="specimen").observe()
        opt = UnknownOracle.from_observation(state)
        assert value.sign.planner(state).value(3) == opt.value(3)
        actor = value.planner(state)
        for setting, row in product(range(2), range(16)):
            episode = UnknownEpisode(tabs, setting, row, 3, target="specimen")
            obs = episode.observe()
            while (j := actor.choose(obs.remaining, obs.live)) is not None:
                assert j in obs.available
                obs = episode.measure(j)
            assert episode.submit(obs.prove()).valid
        with pytest.raises(ValueError):
            value.planner(state, priority=range(6))
        for x in (True, -1, 1.5):
            with pytest.raises(ValueError):
                actor.choose(x)
        with pytest.raises(ValueError):
            actor.choose(2, 0)
    with pytest.raises(ValueError):
        Utility(float("nan"), 0, 1)
    assert value(4, 2) < 0 < value(3, 2)
    many = UnknownEpisode(label_tables(), 0, 1, 3, target="specimen").observe()
    cost = value.sign.planner(many).value(3)
    assert cost == UnknownOracle.from_observation(many).value(3)


def test_export_two_arms():
    def cli(*args):
        cmd = [sys.executable, "-BS", "-m", "probefork", "placement", "--domain", "circuit"]
        return json.loads(subprocess.check_output([*cmd, *args], cwd=ROOT))
    arm_a, arm_b = [Family.from_dict(cli("--arrangement", k)) for k in ("A", "B")]
    assert arm_a.base == arm_b.base and arm_a.right != arm_b.right
    forced = Placement(arm_a, arm_b.right).check()
    result = cli()
    assert result["forced"] == dict(zip("AB", map(list, forced), strict=True))
    assert result["shared"] < result["separate"]


@pytest.mark.parametrize("track", ("select", "submit"))
def test_gym_placement_obs_and_real_execution(track):
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    import probefork.gym
    from probefork.unknown_gym import action, observation

    assert probefork.gym
    pool = [generate_placement(124000022, attempts=1)]
    env = gym.make("ProbeFork-Placement-v0", pool=pool, track=track)
    check_env(env.unwrapped, skip_render_check=True)
    seen = set()
    for seed in range(16):
        obs, info = env.reset(seed=seed)
        assert info == {} and obs["possible"].tolist() == [1, 1]
        seen.add(obs["predictions"].tobytes())
        planner = Utility(3, 1, -2).planner(observation(obs))
        while True:
            public = observation(obs)
            j = planner.choose(public.remaining, public.live)
            move = action(obs, j) if track == "submit" else (7 if j is None else j)
            obs, reward, terminal, truncated, info = env.step(move)
            assert not truncated
            if terminal:
                assert info["valid"] and info["spent"] <= 3
                assert reward == int(len(observation(obs).specimens()) == 1)
                break
    assert len(seen) == 2
    env.close()
    with pytest.raises(ValueError, match="empty placement"):
        gym.make("ProbeFork-Placement-v0", pool=[])
