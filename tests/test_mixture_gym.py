"""Play through the registered small and very large count environments."""

import pytest

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")
pytest.importorskip("probefork.gym")
from probefork import Mixture  # noqa: E402


def integer(bits):
    return sum(int(bit) << j for j, bit in enumerate(bits))


@pytest.mark.parametrize("k,compact,physical", [(4, True, True), (34, False, True), (77, True, False)])
def test_counts_gym_mechanism_pair(k, compact, physical):
    cfg = dict(family="mixture", order=k, compact=compact, grating=physical, shuffle=True)
    envs = [gym.make("ProbeFork-Counts-v0", arm=arm, **cfg) for arm in ("left", "right")]
    try:
        active = [e.reset(seed=601) for e in envs]
        assert all(not info for _, info in active)
        views = [out for out, _ in active]
        for obs in views:
            assert set(obs) == {"survivors", "counts", "readings", "remaining"}
            assert integer(obs["survivors"]) == Mixture(k, compact=compact).n
        assert all(np.array_equal(views[0][a], views[1][a]) for a in views[0])
        for i, e in enumerate(envs):
            obs = views[i]
            for step in range(k + 1):
                assert e.observation_space.contains(obs)
                mask = e.unwrapped.action_masks()
                n = integer(obs["survivors"])
                pairs = [[integer(a) for a in b] for b in obs["counts"]]
                assert all(sum(p) == (n if mask[j] else 0) for j, p in enumerate(pairs))
                j = max(range(len(pairs)), key=lambda idx: min(pairs[idx]))
                assert mask[j] and min(pairs[j]) > 0
                obs, reward, done, truncated, info = e.step(j)
                assert integer(obs["survivors"]) == pairs[j][int(obs["readings"][j])]
                assert not truncated
                if done:
                    assert info["valid"] and info["spent"] == step + 1
                    assert reward == float(integer(obs["survivors"]) == 1)
                    break
                assert reward == 0 and not info
            assert done
            with pytest.raises(RuntimeError):
                e.step(0)
    finally:
        for e in envs:
            e.close()


def test_base_menu_illegal_action_and_configuration():
    e = gym.make("ProbeFork-Counts-v0", order=10, family="mixture", arm="base")
    try:
        e.reset(seed=12)
        e.step(1)
        _, reward, done, _, report = e.step(1)
        assert reward == -1 and done and not report["valid"]
    finally:
        e.close()
    for kwargs in (dict(compact=True), dict(family="unknown"), dict(family="mixture", threshold=19)):
        with pytest.raises(ValueError):
            gym.make("ProbeFork-Counts-v0", **kwargs)
