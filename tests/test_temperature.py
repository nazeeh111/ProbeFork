"""Temperature scaling must leave the evidence unchanged and use paired draws."""

import pytest

np = pytest.importorskip("numpy", minversion="2")
metrics = pytest.importorskip("experiments.temperature.metrics")
analysis = pytest.importorskip("experiments.temperature.analyze")


def test_brier_grid_and_calibration_objective():
    rng = np.random.default_rng(224)
    z = rng.normal(size=(5, 17, 3))*7
    truth = rng.integers(3, size=(5, 17))
    grid = metrics.GRID
    brier = metrics.loss_grid(z, truth, brier=True)
    nll = metrics.loss_grid(z, truth)
    for i in (0, 19, 40, 80):
        # Compute each squared component directly, without the production identity.
        mass = np.exp(z / grid[i])
        p = mass / mass.sum(-1, keepdims=True)
        y = np.eye(3)[truth]
        score = ((p-y)**2).sum(-1)
        log = -np.log((p*y).sum(-1))
        np.testing.assert_allclose(brier[:, i], score.mean(1), atol=2e-14, rtol=0)
        np.testing.assert_allclose(nll[:, i], log.mean(1), atol=2e-14, rtol=1e-14)
        observed = metrics.evaluate(z, truth, grid[i])
        np.testing.assert_allclose(observed[0], score, atol=2e-14, rtol=0)
        np.testing.assert_allclose(observed[1], log, atol=2e-14, rtol=1e-14)
        np.testing.assert_array_equal(observed[-1], z.argmax(-1))
    for v in (0., -1., np.nan, np.ones(4), np.array([np.inf]*5)):
        with pytest.raises(ValueError):
            metrics.evaluate(z, truth, v)


def test_high_confidence_refusals_are_not_unsupported_positives():
    z = np.array([[[18, 0, 0], [0, 0, 18], [0, 18, 0], [0, 0, 18], [0, 18, 0]]])
    truth = np.array([[1, 0, 1, 2, 1]])
    exact = np.array([[1, 1, 0, 1, 1]], dtype=bool)
    accepted = np.array([[0, 0, 0, 1, 1]], dtype=bool)
    cost = np.full_like(truth, 3)
    raw = metrics.evaluate(z, truth, 1.)
    m, bins = analysis.summary({}, raw, truth, accepted, cost, exact)
    assert (m["confident_errors"], m["confident_missed"], m["confident_unsupported"]) == (2, 1, 1)
    assert (m["correct"], m["accepted"], m["confident_invalid_positive"]) == (3, 2, 2)
    assert bins[-1]["correct"] == 3 and sum(b["total"] for b in bins) == 5
    with pytest.raises(ValueError):
        analysis.summary({}, raw, truth, ~accepted, cost, exact)


def test_bootstrap_refits_each_temperature_before_testing():
    rng = np.random.default_rng(6134)
    nll = rng.random((2, 2, 3, 6, 81))
    # Include a tie across the entire grid for one reader.
    nll[0, 0, 1] = 1.
    losses = rng.random((2, 3, 81, 8))
    draws = {k: rng.integers(n, size=(13, n)) for k, n in
             (("seeds", 3), ("fit_circuit", 6), ("fit_optics", 6), ("optics", 8))}
    actual = analysis.score_replicates(nll, losses, draws, chunk=5)
    expected = []
    for replicate, readers in enumerate(draws["seeds"]):
        scores = []
        for s in readers:
            a = draws["fit_circuit"][replicate]
            b = draws["fit_optics"][replicate]
            x = draws["optics"][replicate]
            cs = nll[0, 0, s, a].mean(0).argmin()
            cr = nll[0, 1, s, a].mean(0).argmin()
            target = nll[1, 1, s, b].mean(0).argmin()
            smol, random = losses[:, s]
            delta = smol[cr, x]-smol[cs, x]
            scores.append([(smol[40, x]-smol[cs, x]).mean(), delta.mean(),
                           (smol[target, x]-smol[cs, x]).mean(),
                           (delta+random[cs, x]-random[cr, x]).mean()])
        expected.append(np.mean(scores, axis=0))
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_archived_optical_reports_preserve_verdict_counts():
    from experiments.temperature.data import ROOT
    batches = []
    for b in (3, 4):
        for arm in ("left", "right"):
            with np.load(ROOT/f"results/reports/optics-{b}-{arm}.npz", allow_pickle=False) as r:
                batches.append((r["logits"], r["truth"], r["temperature"]))
    z = np.concatenate([x[0] for x in batches], axis=-2)
    y = np.concatenate([x[1] for x in batches], axis=-1)
    assert y.size == 245760
    for scale, wrong, score in ((1., 20669, .42525625), (batches[0][2], 23106, .44145297)):
        risk, _, confidence, pred = metrics.evaluate(z, y, scale)
        errors = (pred != y) & (confidence >= .95)
        assert errors.sum() == wrong
        assert (pred[errors] == 2).all()
        assert risk.mean() == pytest.approx(score, abs=1e-8)
