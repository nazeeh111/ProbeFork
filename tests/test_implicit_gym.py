"""The count view reveals a real reading and conditional forecasts, never the hidden row."""

import pytest

from probefork import Implicit, start_counts

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")

pytest.importorskip("probefork.gym")


def identical(a, b):
    return a.keys() == b.keys() and all(np.array_equal(v, b[k]) for k, v in a.items())


def decode(vec):
    return sum(int(x) << i for i, x in enumerate(vec))


@pytest.mark.parametrize("k,grating", [(3, False), (4, True), (18, True), (28, False)])
def test_matching_reset_prefix_and_physics(k, grating):
    plain = gym.make("ProbeFork-Counts-v0", order=k, arm="left")
    a = gym.make("ProbeFork-Counts-v0", order=k, arm="left", grating=grating)
    b = gym.make("ProbeFork-Counts-v0", order=k, arm="right", grating=grating)
    try:
        for e in (a, b, plain):
            e.action_space.seed(5)
        assert a.action_space.n == k + 5
        x, info = a.reset(seed=0)
        y, other = b.reset(seed=0)
        z, third = plain.reset(seed=0)
        assert not (info or other or third)
        assert set(x) == {"counts", "survivors", "readings", "remaining"}
        assert (
            identical(x, y)
            and identical(x, z)
            and decode(x["survivors"]) == start_counts(k)["rows"]
        )
        for j in range(k):
            assert identical(x, y)
            x, r, done, trunc, info = a.step(j)
            y, s, end, cut, other = b.step(j)
            z, t, fin, stop, third = plain.step(j)
            assert identical(x, z) and x["readings"][j] == y["readings"][j]
            assert r == s == t and done == end == fin and not (trunc or cut or stop)
            assert a.observation_space.contains(x)
            if done:
                break
            assert not a.unwrapped.action_masks()[j]
            for item in (x, y):
                for action, sizes in enumerate(item["counts"]):
                    n = sum(decode(v) for v in sizes)
                    assert n == (decode(item["survivors"]) if action > j else 0)
    finally:
        for env in (a, b, plain):
            env.close()


def test_forecasts_can_change_after_order():
    env = [gym.make("ProbeFork-Counts-v0", order=3, arm=a) for a in ("left", "right")]
    try:
        for e in env:
            e.reset(seed=0)
            e.step(3)
            e.step(4)
        a, b = (e.step(5)[0] for e in env)
        assert np.array_equal(a["readings"], b["readings"])
        assert decode(a["survivors"]) == decode(b["survivors"]) == 3
        assert [tuple(map(decode, x["counts"][6])) for x in (a, b)] == [(1, 2), (2, 1)]
    finally:
        for e in env:
            e.close()


@pytest.mark.parametrize("bad", [-1, True, np.bool_(True), np.uint64(2**63), 8, 0.0, [1], {}, None])
def test_malformed_actions_and_repeat(bad):
    env = gym.make("ProbeFork-Counts-v0")
    try:
        env.reset(seed=12)
        _, reward, done, cut, info = env.step(bad)
        assert reward == -1 and done and not cut and not info["valid"]
        with pytest.raises(RuntimeError):
            env.step(1)
        env.reset(seed=12)
        env.step(1)
        assert env.step(1)[1] == -1
    finally:
        env.close()


def test_shuffle_and_ambiguity_evidence():
    a = gym.make("ProbeFork-Counts-v0", order=5, arm="base", budget=8, shuffle=True)
    try:
        first, _ = a.reset(seed=12)
        expected = {k: v.copy() for k, v in first.items()}
        first["readings"][:] = 0
        first["survivors"][:] = 0
        assert a.unwrapped.action_masks().all()
        assert identical(a.reset(seed=12)[0], expected)
        while True:
            j = int(a.unwrapped.action_masks().argmax())
            obs, r, end, _, info = a.step(j)
            if end:
                assert r == 1 and info["valid"] and info["status"] in ("identified", "ambiguous")
                assert decode(obs["survivors"]) in (1, 2)
                break
        a.reset(seed=33)
        assert a.step(Implicit(5, "base").m)[1] == 0
    finally:
        a.close()
