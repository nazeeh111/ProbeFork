"""Compare common-frequency temperature fits against explicit within-category means."""

import pytest

np = pytest.importorskip("numpy", minversion="2")
mix = pytest.importorskip("experiments.temperature.standardize")


def test_stratum_reweighting():
    rng = np.random.default_rng(11)
    losses = rng.random(size=(6, 3, 4, 16, 7))
    labels = rng.integers(3, size=losses.shape[:-1])
    labels[:, 1, 0] %= 2
    # Keep the first three names as anchors for the remaining categories.
    labels[..., :2] = np.arange(2)
    labels[:, :, 1:, 2] = 2
    labels[:, 0, 0, 2] = 2
    labels[:, 2, 0, 2] = 2
    active = np.eye(3)[labels]
    counts = active.sum(-2)
    totals = np.einsum("npskc,npskg->npscg", active, losses)
    draws = rng.integers(0, len(labels), size=(10, len(labels)))
    weights = mix.frequencies(draws)
    result, dropped = mix.fit_mix(counts, totals, weights, chunk=3)
    assert dropped == len(draws)
    for i, rows in enumerate(draws):
        risk = np.zeros((3, 7))
        for s in range(4):
            y = labels[rows, :, s]
            z = losses[rows, :, s]
            weights = [(y == c).mean() for c in range(3) if s or c < 2]
            for c, pct in enumerate(weights):
                for p in range(3):
                    conditional = z[:, p][y[:, p] == c].mean(0)
                    risk[p] += pct*conditional/sum(weights)/4
        np.testing.assert_array_equal(result[i], risk.argmin(-1))
    counts[:, 0, 0, :2] = 0
    with pytest.raises(ValueError, match="no shared verdict"):
        mix.fit_mix(counts, totals, np.ones((1, len(labels))))


def test_logit_contributions_and_paired_draws():
    rng = np.random.default_rng(17)
    z = rng.normal(size=(7, 2, 2, 16, 3))
    y = rng.integers(3, size=z.shape[:-1])
    counts, loss = mix.strata(z, y)
    assert np.all(counts.sum(-1) == 16)
    direct = mix.evaluate(z, y, 1.)[1]
    np.testing.assert_allclose(loss[..., 40].sum(-1), direct.sum(-1).reshape(7, 4))
    brier = rng.random((4, 6, 7))
    chosen = rng.integers(0, 6, size=(11, 3, 4)).astype(np.uint8)
    readers = rng.integers(0, 4, (11, 4))
    pairs = rng.integers(0, 7, (11, 7))
    result = mix.scores(brier, chosen, mix.frequencies(pairs), mix.frequencies(readers), chunk=4)
    for i, row in enumerate(result):
        for p in range(3):
            scores = [brier[s, chosen[i, p, s], m] for s in readers[i] for m in pairs[i]]
            assert row[p] == pytest.approx(np.mean(scores))
