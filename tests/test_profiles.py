"""Behavior of the packaged all-profile pairs and public experiment interfaces."""

from collections import Counter

import pytest

from probefork import Episode, Family, Oracle, profile_pair, prove
from probefork.profiles import SIZES, _records
from tools.census import read


def test_sampler_rebuild_has_no_scores_or_silent_overwrites(tmp_path):
    import gzip

    from tools.profile_panels import export

    out = tmp_path / "profiles.tsv.gz"
    first = export(out)
    assert first == export(out) and first["records"] == 3338
    rows = gzip.decompress(out.read_bytes()).splitlines()
    assert tuple(tuple(map(int, row.split())) for row in rows) == _records()
    out.write_bytes(gzip.compress(b"wrong\n"))
    with pytest.raises(ValueError, match="existing projection"):
        export(out)
    assert gzip.decompress(out.read_bytes()) == b"wrong\n"


def test_small_package_matches_full_census_without_oracle_labels():
    rows = _records()
    assert rows == tuple(tuple(entry[:4]) for entry in read())
    assert len(rows) == 3338
    assert sum(w for _, w, _, _ in rows) == 356352


@pytest.mark.parametrize("n", [*SIZES, None])
def test_distinct_physics_same_profile_challenge(n):
    for sample in (17, 105):
        f = profile_pair(sample, n=n, domain="optics")
        assert f == Family.from_dict(f.as_dict())
        chip = profile_pair(sample, n=n)
        assert f.slot == chip.slot
        for key in ("base", "left", "right", "control"):
            assert getattr(f, key).compile() == getattr(chip, key).compile()
        a, b = f.left.compile(), f.right.compile()
        assert len(a.blocks) == len(b.blocks) == a.n
        assert a.n == n or (n is None and a.n in SIZES)
        assert [i for i in range(5) if a.columns[i] != b.columns[i]] == [f.slot]
        words = [[sum(x << j for j, x in enumerate(row)) for row in t.rows()] for t in (a, b)]
        for mask in range(32):
            x, y = (Counter(w & mask for w in each) for each in words)
            if mask.bit_count() <= 2:
                assert x == y
            assert sorted(x.values()) == sorted(y.values())
        left, right = ([value.solved for value in Oracle(t).q(3)] for t in (a, b))
        assert max(x + y for x, y in zip(left, right, strict=True)) < max(left) + max(right)
        for p in (f.left, chip.right):
            e = Episode(p, row=1, budget=3)
            state = e.measure(f.slot)
            report = prove(state.table, state.history)
            assert e.submit(report).valid and 1 in report.candidates


def test_profile_validation():
    for n in (False, 16.0, 10, 17, 24):
        with pytest.raises(ValueError):
            profile_pair(1, n=n)
    with pytest.raises(ValueError):
        profile_pair(1, domain="iras")


def test_named_projection_is_exact_and_fails_closed(tmp_path):
    import gzip

    from probefork.profiles import _named_records
    from tools.named_panels import project, records

    location = tmp_path / "nested" / "named.tsv.gz"
    first = project(location)
    assert first == project(location) and first["records"] == 150
    assert tuple(records()) == _named_records()
    assert sum(w for _, w, *_ in _named_records()) == 1520640
    location.write_bytes(gzip.compress(b"corrupt\n"))
    with pytest.raises(ValueError, match="projection"):
        project(location)
    assert gzip.decompress(location.read_bytes()) == b"corrupt\n"


@pytest.mark.parametrize("n", [26, 28, 30, 32, 34, None])
def test_named_pair_both_renderers(n):
    from probefork import named_pair
    from probefork.selector import Selector

    f = named_pair(29, n=n, domain="optics")
    assert f == Family.from_dict(f.as_dict())
    chip = named_pair(29, n=n, domain="circuit")
    assert chip.slot == f.slot
    for key in ("base", "left", "right", "control"):
        assert getattr(f, key).compile() == getattr(chip, key).compile()
    a, b = f.left.compile(), f.right.compile()
    assert a.n == n or n is None
    assert len(a.blocks) == len(b.blocks) == a.n
    assert [i for i in range(6) if a.columns[i] != b.columns[i]] == [f.slot]
    words = [[sum(x << j for j, x in enumerate(r)) for r in t.rows()] for t in (a, b)]
    for mask in range(64):
        x, y = (Counter(w & mask for w in each) for each in words)
        if mask.bit_count() <= 2:
            assert x == y
        assert sorted(x.values()) == sorted(y.values())
        assert all((x[i & mask] == 1) == (y[j & mask] == 1) for i, j in zip(*words, strict=True))
    left, right = ([value.solved for value in Oracle(t).q(3)] for t in (a, b))
    assert max(left) == max(right)
    assert max(x + y for x, y in zip(left, right, strict=True)) == max(left) + max(right) - 1
    episode = Episode(f.left, row=a.n - 1, budget=3)
    policy = Selector(a)
    obs = episode.observe()
    while obs.available and a.splitters(obs.live):
        obs = episode.measure(policy.choose(obs.live, obs.remaining))
    assert episode.submit(prove(obs.table, obs.history)).valid


def test_named_rejects_wrong_size_and_domain():
    from probefork import named_pair

    for n in (False, 26.0, 24, 38):
        with pytest.raises(ValueError):
            named_pair(0, n=n)
    with pytest.raises(ValueError):
        named_pair(1, domain="optical")


def test_named_select_gym():
    gym = pytest.importorskip("gymnasium")
    import probefork.gym  # noqa: F401
    from probefork import named_pair

    f = named_pair(11, n=34, domain="optics")
    env = gym.make("ProbeFork-Select-v0", n=34, m=5, pool=[f.left, f.right], budget=3)
    try:
        for seed in (17, 4, 11, 43):
            obs, info = env.reset(seed=seed)
            assert not info and env.observation_space.contains(obs)
            assert obs["predictions"].shape == (34, 6)
            for _ in range(3):
                j = next(i for i, ok in enumerate(env.unwrapped.action_masks()) if ok)
                obs, reward, done, truncated, info = env.step(j)
                assert env.observation_space.contains(obs) and not truncated
                if done:
                    break
            assert done and info["valid"] and reward in (0, 1)
    finally:
        env.close()
