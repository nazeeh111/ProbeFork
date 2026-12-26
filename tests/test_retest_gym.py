"""Run the reset exercise through the public Gymnasium API."""

import pytest

np = pytest.importorskip("numpy")

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

import probefork.gym  # noqa: F401
from probefork.retest_gym import VERDICTS, observation


@pytest.mark.parametrize("track", ["select", "verdict"])
def test_end_to_end(track):
    env = gym.make("ProbeFork-Retest-v0", track=track, redraw=None)
    base = env.unwrapped
    check_env(base, skip_render_check=True)
    seen = set()
    for seed in range(96):
        data, info = env.reset(seed=seed)
        assert not info and env.observation_space.contains(data)
        for _ in range(9):
            v = observation(data)
            mask = base.action_masks()
            assert tuple(np.flatnonzero(mask[:base.width])) == v.available
            assert mask[base.width:].all()
            j = v.choose()
            if j is None:
                j = base.width + (VERDICTS.index(v.prove().verdict) if track == "verdict" else 0)
            data, reward, done, cutoff, info = env.step(j)
            assert env.observation_space.contains(data) and not cutoff
            if done:
                truth = observation(data).prove().verdict
                seen.add(truth)
                assert reward == (truth != "unresolved")
                assert info["valid"] and info["equivalent"] == (truth == "equivalent")
                assert info["identified"] == (truth in ("A", "B"))
                assert not data["available"].any()
                with pytest.raises(RuntimeError):
                    base.action_masks()
                break
            assert reward == 0 and not info
        else:
            pytest.fail("no terminal report")
    assert seen.issuperset({"equivalent", "unresolved"}) and seen.intersection({"A", "B"})
    env.close()


def test_frozen_matches_until_retest_and_premature_claims_fail():
    blind, reset = [gym.make("ProbeFork-Retest-v0", track="verdict", redraw=d)
                    for d in (False, True)]
    for seed in range(4):
        a, b = blind.reset(seed=seed)[0], reset.reset(seed=seed)[0]
        assert a["redraw"] == 0 and b["redraw"] == 1
        for j in (0, 9, 2):
            a, b = [e.step(j)[0] for e in (blind, reset)]
            np.testing.assert_equal(a["history"], b["history"])
        assert blind.step(12)[1] == 1
        assert reset.step(12)[1] == -1
    for invalid in [True, 1., np.ma.masked_array(1, mask=True), 15, -1, 0]:
        reset.reset(seed=6)
        reset.step(0)
        _, reward, done, cutoff, info = reset.step(invalid)
        assert done and not cutoff and reward == -1 and not info["valid"]
    blind.close()
    reset.close()


def test_equal_laws_no_proof_and_success_have_distinct_terminal_records():
    env = gym.make("ProbeFork-Retest-v0", design="flags", order=2, budget=4, track="verdict")
    check_env(env.unwrapped, skip_render_check=True)
    data, _ = env.reset(seed=19)
    view = observation(data)
    assert view.design == "flags" and view.no_proof and not view.equivalent
    assert env.step(view.e+1+VERDICTS.index("equivalent"))[1] == -1
    env.reset(seed=19)
    _, reward, done, _, info = env.step(view.e+1+VERDICTS.index("no-proof"))
    assert done and reward == 1 and info["no_proof"]
    assert not info["equivalent"] and not info["identified"]
    env.close()

    env = gym.make("ProbeFork-Retest-v0", design="flags", order=2, budget=5)
    hits = 0
    for seed in range(64):
        data, _ = env.reset(seed=seed)
        for _ in range(5):
            view = observation(data)
            j = view.choose()
            data, _, done, _, info = env.step(view.e+1 if j is None else j)
            if done:
                assert not info["equivalent"] and not info["no_proof"]
                hits += int(info["identified"])
                break
        assert done
    assert 0 < hits < 64
    env.close()
