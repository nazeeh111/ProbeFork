"""Verify that only the declared channels disclose the hidden setting."""

import pytest

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")
pytest.importorskip("probefork.gym")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from probefork import FeedbackEpisode, ForecastInstrument, feedback_action  # noqa: E402
from probefork.feedback import VIEWS  # noqa: E402
from probefork.feedback_gym import optimal_action  # noqa: E402


def decode(v):
    return sum(int(bit) << i for i, bit in enumerate(v))


@pytest.mark.parametrize("guarded,k", [(True, 3), (False, 4), (True, 7), (True, 75)])
def test_matched_observations(guarded, k):
    envs = [
        gym.make("ProbeFork-Feedback-v0", order=k, guarded=guarded, view=v, grating=True)
        for v in ("raw", "counts", "known")
    ]
    try:
        first = [e.reset(seed=707) for e in envs]
        assert all(info == {} for _, info in first)
        raw, counts, known = [obs for obs, _ in first]
        assert known["arm"] and not raw["arm"] and not counts["arm"]
        assert not raw["counts"].any() and not known["counts"].any()
        m = ForecastInstrument(k, ("left", "right")[known["arm"] - 1], guarded)
        order = (*range(k - 1), m.e, k - 1)
        for depth, j in enumerate(order):
            hist = tuple((int(a), int(b)) for a, b in raw["history"] if a >= 0)
            assert set(raw) == {"history", "counts", "arm", "remaining"}
            assert len(hist) == depth and raw["remaining"][0] == k + 1 - depth
            assert np.array_equal(raw["history"], counts["history"])
            assert np.array_equal(known["history"], counts["history"])
            assert all(e.observation_space.contains(o) for e, o in zip(envs, (raw, counts, known)))
            predictions = m.branches(hist)
            assert all(
                tuple(map(decode, bits)) == predictions.get(i, (0, 0))
                for i, bits in enumerate(counts["counts"])
            )
            if depth < k:
                assert ForecastInstrument(k, "right", guarded).branches(hist) == predictions
                assert ForecastInstrument(k, "left", guarded).branches(hist) == predictions
            mask = envs[0].unwrapped.action_masks()
            assert mask[j] and mask[-1] and mask.sum() == m.m + 1 - depth
            transitions = [e.step(j) for e in envs]
            raw, counts, known = [s[0] for s in transitions]
            if depth < k:
                assert all(x[1:] == (0.0, False, False, {}) for x in transitions)
            else:
                assert all(x[2] and not x[3] and x[-1]["valid"] for x in transitions)
                assert all(x[1:] == transitions[0][1:] for x in transitions)
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize("view", VIEWS)
def test_actual_reference_actions_and_illegal_measurements(view):
    env = gym.make("ProbeFork-Feedback-v0", order=3, view=view)
    try:
        check_env(env.unwrapped, skip_render_check=True, skip_close_check=True)
        for seed in range(9):
            obs, _ = env.reset(seed=seed)
            # Only the test harness reconstructs the private draw.
            rng = np.random.default_rng(seed)
            arm = ("left", "right")[int(rng.integers(2))]
            m = ForecastInstrument(3, arm)
            n = 31
            while n >= m.n:
                n = rng.bytes(1)[0] & 31
            ref = FeedbackEpisode(m, m.unrank(n), view=view)
            while True:
                a = optimal_action(obs)
                j = feedback_action(ref.observe())
                assert a == (j if j is not None else m.m)
                result = ref.step(j)
                obs, reward, done, truncated, info = env.step(a)
                assert (result is not None) == done and not truncated
                if done:
                    assert result[1].reward == reward and info["spent"] == result[1].spent
                    assert not obs["counts"].any()
                    break
        for bad in (0, -1, True, 0.5, "1", [1], np.array([0])):
            env.reset(seed=101)
            env.step(0)
            _, reward, done, truncated, info = env.step(bad)
            assert reward == -1 and done and not truncated and not info["valid"]
            with pytest.raises(RuntimeError):
                env.step(1)
    finally:
        env.close()



@pytest.mark.parametrize("channel", ("flip", "erase"))
def test_one_bit_gym(channel):
    from fractions import Fraction

    from probefork import Signal

    spec = Signal(Fraction(2, 5), channel)
    env = gym.make("ProbeFork-Feedback-v0", view="signal", order=4, guarded=False,
                   signal=spec, grating=True)
    raw = gym.make("ProbeFork-Feedback-v0", order=4, guarded=False)
    try:
        check_env(env.unwrapped, skip_render_check=True, skip_close_check=True)
        seen = []
        for i in range(24):
            inp, _ = env.reset(seed=17 if not i else None)
            other, _ = raw.reset(seed=17 if not i else None)
            for j in (0, 1, 2, 5):
                assert np.array_equal(inp["history"], other["history"])
                assert (inp["message"] == -1).all() and not inp["counts"].any()
                inp, _, done, _, info = env.step(j)
                other = raw.step(j)[0]
                assert not done and not info
            assert np.array_equal(inp["history"], other["history"])
            assert env.observation_space.contains(inp)
            ask, response = inp["message"]
            assert ask in (3, 4) and not inp["arm"] and not inp["counts"].any()
            seen.append(int(response))
            move = optimal_action(inp, signal=spec)
            assert move in (3, 4)
            final, reward, done, truncated, info = env.step(move)
            assert done and not truncated and reward in (0, 1) and info["valid"]
            assert (final["message"] == -1).all()
        if channel == "erase":
            assert -1 in seen and len(set(seen)) > 1
        else:
            assert set(seen) == {0, 1}
    finally:
        env.close()
        raw.close()



@pytest.mark.parametrize("view", VIEWS)
def test_mixed_and_balance_views_preserve_legality(view):
    from probefork import DisclosureDesign

    for family in ("balance", DisclosureDesign(4, 1, 3, False)):
        env = gym.make("ProbeFork-Feedback-v0", order=4, guarded=False, family=family, view=view)
        try:
            for seed in range(7):
                obs, _ = env.reset(seed=seed)
                while True:
                    valid = env.unwrapped.action_masks()
                    assert valid.sum() == env.action_space.n - (5 - obs["remaining"][0])
                    if view == "mask":
                        assert not (obs["informative"] & ~valid[:-1]).any()
                    assert env.observation_space.contains(obs)
                    a = optimal_action(obs, family=family)
                    obs, reward, done, truncated, info = env.step(a)
                    assert not truncated
                    if done:
                        assert info["valid"] and reward in (0.0, 1.0)
                        break
        finally:
            env.close()
