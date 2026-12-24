"""Controls for the strict population, input permutations and planned contrasts."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy", minversion="2.0")

analyze = pytest.importorskip("experiments.strict.analyze")
data = pytest.importorskip("experiments.strict.data")


@pytest.fixture(scope="module")
def source():
    return data.population()


def test_replacement_keeps_each_old_doubleton_and_marginals(source):
    a, b = source["strict"], source["replaced"]
    assert a.shape == b.shape == (1560, 2, 5)
    assert source["weights"].sum() == 161280
    assert np.array_equal(a[:, :, :4], b[:, :, :4])
    assert (b[:, 0, 4] != b[:, 1, 4]).all()
    assert np.array_equal(np.bitwise_count(a[:, :, 4]), np.bitwise_count(b[:, :, 4]))
    words = (a[:, 0, :4, None] >> np.arange(16)) & 1
    repeated = (words[:, :, :, None] == words[:, :, None, :]).all(1).sum(2) > 1
    changed = ((a[:, :, 4] ^ b[:, :, 4])[:, :, None] >> np.arange(16)) & 1
    assert repeated.any(1).all() and not (changed & repeated[:, None, :]).any()
    original = np.all(np.sort(a[:, :, 4]) == np.sort(b[:, :, 4]), axis=1)
    assert (original.sum(), source["weights"][original].sum()) == (4, 416)


def test_apart_moves_complete_draw_including_noise_and_priority(source):
    draw = data.schedule(1009, source["weights"], 8)
    together = data.arrange(source, draw, "together")
    apart = data.arrange(source, draw, "apart")
    for mode in ("paired", "restricted"):
        for x, y in zip(together, data.arrange(source, draw, mode), strict=True):
            assert np.array_equal(x, y)
    for k, (x, y) in enumerate(zip(together, apart, strict=True)):
        if k == 3:  # time, measurement, episode, action
            x, y = x.transpose(0, 2, 1, 3), y.transpose(0, 2, 1, 3)
        assert np.array_equal(x[:, ::2], y[:, ::2])
        assert np.array_equal(np.roll(x[:, 1::2], 4, axis=0), y[:, 1::2])
    assert np.array_equal(np.sort(apart[0].ravel()), np.arange(768))
    assert np.array_equal(together[2][:, ::2], together[2][:, 1::2])
    assert not np.array_equal(together[3][:, :, ::2], together[3][:, :, 1::2])
    with pytest.raises(ValueError, match="even"):
        data.schedule(1009, source["weights"], 3)
    with pytest.raises(ValueError, match="method"):
        data.arrange(source, draw, "other")


def test_observed_control_incidence(source):
    from experiments import native

    if (
        not native.OBJECT.exists()
        or native.OBJECT.stat().st_mtime_ns < native.SOURCE.stat().st_mtime_ns
    ):
        pytest.skip("compile with python -m experiments.native")
    stats = analyze.diagnose(source)
    assert stats["strict"]["weighted"]["all_three"] == 161280
    assert stats["replaced"]["weighted"] == {
        "labeled_pairs": 1536,
        "all_profiles": 480,
        "disjoint": 22096,
        "original_set": 416,
        "all_three": 416,
        "total": 161280,
    }


def test_pair_seed_before_resampling_and_adjust_only_primary():
    methods = {s for pair in analyze.TARGETS + analyze.SECONDARY for s in pair}
    rows = []
    for size in ("heldout", "16", *map(str, analyze.HELD)):
        for method in sorted(methods):
            for i, seed in enumerate(("",) if method == "step_last" else data.SEEDS):
                # Offsets make a paired contrast degenerate, but the
                # individual means have nonzero uncertainty.
                value = (i + int(method == "together")) / 16
                rows.append(
                    {
                        "rows": size,
                        "policy": method,
                        "seed": seed,
                        "success": value,
                        "opening": value,
                        "both": value,
                        "switch": value,
                    }
                )
    result = analyze.comparisons(list(reversed(rows)))
    primary = [x for x in result if x["primary"]]
    assert len(primary) == 3
    for row, pair, delta in zip(primary, analyze.TARGETS, (1, 1, -1), strict=True):
        assert (row["a"], row["b"]) == pair
        assert row["rows"] == "heldout" and row["metric"] == "success"
        assert row["difference"] == row["lo"] == row["hi"] == delta / 16
        assert row["positive"] == (12 if delta > 0 else 0)
        assert row["level"] == 1 - 0.05 / 3
    assert all(x["level"] == 0.95 for x in result if not x["primary"])
    with pytest.raises(ValueError, match="duplicate"):
        analyze.comparisons([*rows, rows[0]])


def test_training_transcript_rejects_wrong_stopping_or_constant_purchase():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.strict.evaluate import outcome

    cols = np.array([[[1, 2, 4, 8, 16]] * 2], np.uint32)
    rows = np.array([[0, 9]], np.uint32)
    choices = np.array([[[0, -1, -1], [0, 1, 2]]], np.int8)
    assert outcome(cols, rows, choices).tolist() == [[True, False]]
    for value, message in ((-1, "stopping"), (0, "uninformative"), (5, "stopping")):
        broken = choices.copy()
        broken[0, 1, 1] = value
        with pytest.raises(ValueError, match=message):
            outcome(cols, rows, broken)
