"""Shared-deadline Gymnasium integration, training and observation boundary."""

# Gymnasium is optional, so feature imports follow the skip check.
# ruff: noqa: E402
import pytest

gym = pytest.importorskip("gymnasium")
import numpy as np
from gymnasium.utils.env_checker import check_env

import probefork.gym  # noqa: F401  (registry)
from probefork import PooledObservation, PooledOracle, generate
from probefork.pooled_gym import PooledEnv, encode, legal
from probefork.realize import construction, realize


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("informative", [False, True])
def test_pooled_registry(serial, informative):
    env = gym.make(
        "ProbeFork-Pooled-v0", serial=serial, informative=informative, render_mode="ansi"
    )
    base = env.unwrapped
    check_env(base)
    policies = {}
    for seed in [0, 1, 4, 7]:
        obs, info = env.reset(seed=seed)
        assert info == {} and env.observation_space.contains(obs)
        assert "possible" in env.render()
        t = base.observe().table
        assert base.observe() == PooledObservation(t, ((), ()), 9)
        if t not in policies:
            policies[t] = PooledOracle(t, serial=serial)
        solver = policies[t]
        visits = []
        while True:
            public = base.observe()
            assert all(np.array_equal(val, obs[k]) for k, val in encode(public).items())
            mask = base.action_masks()
            assert np.array_equal(mask, legal(public, serial=serial, informative=informative))
            move = solver.choose(public)
            act = base.submit
            if move is not None:
                d, j = move
                visits.append(d)
                act = d * base.m + j
            assert mask[act]
            obs, r, done, trunc, info = env.step(np.int64(act))
            assert not trunc and env.observation_space.contains(obs)
            if done:
                assert info["valid"] and info["spent"] == len(visits)
                assert r == float("unresolved" not in info["verdicts"])
                break
            assert not r and not info
        if serial:
            assert visits == sorted(visits)
        with pytest.raises(RuntimeError):
            base.action_masks()
        with pytest.raises(RuntimeError):
            env.step(0)
    env.close()


def test_pooled_masks_public_and_independent_of_output_edits():
    panel = generate(17, domain="circuit").left
    env = PooledEnv(pool=(panel,), copies=3, budget=7)
    with pytest.raises(RuntimeError):
        env.observe()
    obs, _ = env.reset(seed=71)
    original = env.observe()
    assert np.all(obs["readings"] == -1)
    for x in obs.values():
        x.fill(0)
    env.action_masks().fill(False)
    assert env.observe() == original
    np.testing.assert_equal(env.action_masks(), np.ones(env.action_space.n, dtype=bool))
    new, _, done, _, _ = env.step(1)
    assert not done and new["readings"][0, 1] in (0, 1)
    assert new["readings"][1, 1] == -1
    assert not env.action_masks()[1] and env.action_masks()[env.m + 1]
    new, r, done, trunc, info = env.step(1)
    assert (r, done, trunc, info["status"]) == (-1.0, True, False, "illegal")
    assert info["spent"] == 1
    env.reset(seed=71)
    assert env.observe() == original
    other = PooledEnv(pool=(panel,), copies=3, budget=7, serial=True)
    other.reset(seed=71)
    assert other.observe() == original
    assert not other.action_masks()[other.m]
    assert other.step(other.m)[1] == -1
    assert env.step(env.submit)[1] == 0


def test_zero_budget_and_invalid_input():
    panel = realize(construction("pooled")).right
    env = PooledEnv(pool=[panel], budget=0)
    obs, _ = env.reset(seed=0)
    assert env.action_masks().sum() == 1
    assert env.step(env.submit)[1:4] == (0.0, True, False)
    for op in [None, True, -1, 0, [1], 2.0, 19, "1", [[1], [2, 0]], np.array([0])]:
        env.reset(seed=10)
        assert env.step(op)[1:4] == (-1.0, True, False)
    for kw in [
        dict(copies=False),
        dict(serial=1),
        dict(informative=1),
        dict(budget=-1),
        dict(render_mode="human"),
        dict(pool=[]),
        dict(pool=[panel, object()]),
        dict(pool=[panel, generate(17).right]),
    ]:
        with pytest.raises(ValueError):
            PooledEnv(**kw)


def test_maskable_learn_and_reload(tmp_path):
    MaskablePPO = pytest.importorskip("sb3_contrib").MaskablePPO
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    env = PooledEnv(informative=True)
    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        device="cpu",
        n_steps=16,
        n_epochs=1,
        batch_size=8,
        gamma=1,
        seed=13,
        policy_kwargs={"net_arch": [16]},
    )
    model.learn(32)
    model.save(tmp_path / "pooled")
    again = MaskablePPO.load(tmp_path / "pooled", device="cpu")
    obs, _ = env.reset(seed=9)
    for _ in range(10):
        mask = env.action_masks()
        action = int(model.predict(obs, deterministic=True, action_masks=mask)[0])
        assert mask[action]
        assert int(again.predict(obs, deterministic=True, action_masks=mask)[0]) == action
        obs, reward, done, _, info = env.step(action)
        if done:
            assert info["valid"] and reward in (0, 1)
            break
    else:
        raise AssertionError("no terminal report at the deadline")
    env.close()
