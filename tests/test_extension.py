"""Pre-deployment checks of score preservation and the paired sampling design."""

from fractions import Fraction

import pytest

from probefork import Utility

np = pytest.importorskip("numpy", minversion="2")
pytest.importorskip("torch")
from experiments.extension import analyze, data, evaluate


def test_count_numerator_and_threshold():
    base = Utility(3, 0, -1)
    new = evaluate.extend(base)
    assert new == Utility(3, 1, -2) and new.sign.limit() is None
    assert base.sign.counterexample(2) is not None
    assert evaluate.check_identity(base, new) < 1e-14
    assert evaluate.extend(new) == new
    for s in range(1, 100):
        for n in range(1, s+1):
            assert new.sign.predicts(s, s-n) == (n == 1)
    with pytest.raises(ValueError):
        evaluate.check_identity(base, base)


def test_arbitrary_scores_and_ties():
    for a, eta, correct in [(2, -1, False), (4, -1, True), (4.01, -1, False),
                            (3, -1, True), (0, 0, False), (-2, 0.5, False)]:
        for b in [0., -0.25, 0.5, 1., 1.75]:
            model = Utility(a, b, eta-b)
            extended = evaluate.extend(model)
            assert (extended.sign.limit() is None) == correct
            assert evaluate.check_identity(model, extended) < 2e-14
            assert evaluate.extend(extended) == extended
            assert Fraction(extended.b)*2+Fraction(extended.c) == 0


def test_exclusions_and_ledger():
    def generate(seed, domain, mode):
        assert (domain, mode) == ("optics", "train")
        if seed == 0:
            return None, (1, 4)
        return dict(system=seed//2, invariants={"x": seed//3}), (1, 4)

    selected, ledger = data.select({0}, {2}, start=0, size=2, generate=generate, encode=lambda p: p)
    assert [p["seed"] for p in selected] == [3, 6]
    assert [p["id"] for p in selected] == ["aperture-00000", "aperture-00001"]
    assert [row[-1] for row in ledger] == [
        "no-qualifying-pair", "collision", "collision", "aperture-00000",
        "collision", "collision", "aperture-00001"
    ]


def test_resample_against_explicit_products():
    cells = np.random.default_rng(9).integers(-12, 13, size=(2, 3, 4, 6))/64
    archive = analyze.bootstrap(cells, 75)
    draws = np.array([cells[:, :, s[:, None], p].mean((2, 3))
                      for s, p in zip(archive["seeds"], archive["pairs"], strict=True)])
    np.testing.assert_array_equal(archive["draws"], draws)
    np.testing.assert_array_equal(archive["endpoints"], np.quantile(draws, [1/240, 239/240], axis=0))


def test_contrast_direction_and_pair_structure():
    names = [f"{m}-{g}-{s}" for m in analyze.METHODS for g in ("fixed", "extended", "circuit")
             for s in analyze.SEEDS]
    names.extend(f"projected-{s}" for s in analyze.SEEDS)
    wins = np.zeros((640, len(names), 32), dtype=bool)
    wins[0, names.index("plan-extended-27101"), :16] = True
    wins[1, names.index("sample-circuit-27124"), :] = True
    wins[2, names.index("projected-27101"), :] = True
    diff, counts = analyze.changes(dict(specimen=wins, roster=np.asarray(names)))
    assert diff.shape == (2, 3, 24, 320)
    assert np.all(diff[0, :, 0, 0] == .25)
    assert diff[1, 1, 23, 0] == -.5
    assert np.all(diff[:, 2, 0, 1] == -.5)
    assert np.count_nonzero(diff) == 6
    assert counts[0]["gained"] == 16 and counts[-1]["lost"] == 32
