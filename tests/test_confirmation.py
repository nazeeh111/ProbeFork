"""Protect the fresh-seed design, control assignments and decision thresholds."""

from hashlib import sha256

import pytest

np = pytest.importorskip("numpy", minversion="2.0")
pytest.importorskip("torch")
pytest.importorskip("safetensors")

census = pytest.importorskip("experiments.census")
analyze = pytest.importorskip("experiments.confirmation.analyze")
evaluate = pytest.importorskip("experiments.confirmation.evaluate")
train = pytest.importorskip("experiments.confirmation.train")


def test_design_and_pinned_inputs():
    assert tuple(range(17001, 17065)) == train.SEEDS
    assert not set(train.SMOKE).intersection(train.SEEDS)
    assert train.digest(train.HERE / "PROTOCOL.md") == train.PROTOCOL
    assert set(analyze.HELD) == {12, 14, 18, 20}
    assert sum(census.COUNT[n] for n in analyze.HELD) == 195072
    assert analyze.RESAMPLES == 50_000 and analyze.BOOTSTRAP == 147523
    for s in (17001, 17021, 17064):
        independent = np.random.default_rng(91_000_000 + s)
        expected = independent.integers(1, 48, size=384, dtype=np.int64)
        assert np.array_equal(train.offsets(s, 384), expected)
    noise = np.random.default_rng(337).normal(size=(4, 3, 96, 5)).astype(np.float32)
    draw = {"index": np.arange(4), "noise": noise}
    rec = train.archive(draw, 17017)
    assert "noise" not in rec and set(rec) == {"index", "offsets", "noise_sha256"}
    assert rec["noise_sha256"].item() == sha256(noise.tobytes()).hexdigest()
    noise[0, 0, 0, 0] += 1
    assert rec["noise_sha256"].item() != train.archive(draw, 17017)["noise_sha256"].item()


def test_partner_permutations_and_invalid_offsets():
    offsets = np.arange(48, dtype=np.int64)
    all_sets = train.matching(offsets)
    for d, match in enumerate(all_sets):
        assert sorted(match) == list(range(96))
        for i in range(48):
            partner = 2 * ((i + d) % 48) + 1
            assert match[2 * i] == partner and match[partner] == 2 * i
    for bad in ([-1], [48], [[1]], [1.0], [True]):
        with pytest.raises(ValueError):
            train.matching(np.asarray(bad))


def test_credit_recovery_on_all_shifts():
    offsets = np.arange(1, 48, dtype=np.int64)
    wins = np.random.default_rng(233).random((47, 96)) < 0.28
    expected = np.zeros_like(wins, dtype=np.float32)
    for mode in train.MODES:
        base = 0.5
        for i, w in enumerate(wins):
            delta = w.astype(np.float32) - np.float32(base)
            expected[i] = delta
            if mode != "together":
                d = int(offsets[i]) if mode == "rotated" else 0
                for pair in range(48):
                    a, b = pair * 2, (pair + d) % 48 * 2 + 1
                    expected[i, a] -= np.float32(0.5) * delta[b]
                    expected[i, b] -= np.float32(0.5) * delta[a]
            base = 0.95 * base + 0.05 * float(np.float32(sum(map(int, w)) / 96))
        assert np.array_equal(evaluate.credit(wins, mode, offsets), expected)
    for bad in (offsets * 0, offsets + 1, -offsets, offsets.astype(float)):
        with pytest.raises(ValueError):
            evaluate.credit(wins, "rotated", bad)
    with pytest.raises(ValueError):
        evaluate.credit(wins.astype(int), "paired", offsets)


def test_fresh_contrast_is_paired_and_ignores_training_size():
    seeds = (17001, 17002, 17003, 17004)
    success = {
        "paired": (0.5, 0.25, 0.75, 0.875),
        "together": (0.375, 0.125, 0.625, 0.75),
        "rotated": (0.25, 0.25, 0.875, 0.75),
    }
    rows = [
        dict(seed=seed, policy=m, rows="heldout", success=success[m][i])
        for m in train.MODES
        for i, seed in enumerate(seeds)
    ]
    rows.append(dict(seed=seeds[0], policy="paired", rows="16", success=1))
    c = analyze.contrasts(list(reversed(rows)), seeds)
    assert c[0]["difference"] == c[0]["lo"] == c[0]["hi"] == 0.125
    assert (c[1]["positive"], c[1]["equal"], c[1]["negative"]) == (2, 1, 1)
    assert c[1]["lo"] < 0 < c[1]["hi"]
    assert analyze.verdict(c) == dict(
        positive_vs_conventional=True, positive_vs_both_controls=False
    )
    for changed in (rows[1:], rows + rows[:1], rows[1:] + [dict(rows[0], success=float("nan"))]):
        with pytest.raises(ValueError):
            analyze.contrasts(changed, seeds)


@pytest.mark.parametrize(
    "lo_a,lo_b,first,both",
    [
        (0.0, 0.04, False, False),
        (0.02, 0.0, True, False),
        (0.001, 0.01, True, True),
        (-0.02, 0.02, False, False),
        (0.02, -0.02, True, False),
    ],
)
def test_directional_criteria_require_strictly_positive_bounds(lo_a, lo_b, first, both):
    rows = [dict(b="together", lo=lo_a), dict(b="rotated", lo=lo_b)]
    assert analyze.verdict(rows) == dict(
        positive_vs_conventional=first, positive_vs_both_controls=both
    )
    with pytest.raises(ValueError):
        analyze.verdict(rows[::-1])
