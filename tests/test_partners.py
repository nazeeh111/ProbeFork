"""Adversarial checks on partner selection and the averaging operation."""

from itertools import permutations, product
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", minversion="2.0")
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from experiments import assignment, partners, quartet, variance
from experiments.train import read_pairs

ROOT = Path(__file__).resolve().parents[1]


def test_averaging_is_an_orbit_mean():
    # All 16 possible return patterns, with sign-changing score components.
    g = torch.tensor([[-2.0, 0.0], [3.0, 3.0], [9.0, -1.0], [2.0, 8.0]], dtype=torch.float64)
    for values in product((0.0, 1.0), repeat=4):
        r = torch.tensor(values, dtype=torch.float64)
        y = r - 0.375
        for name, match in (("reciprocal", [1, 0, 3, 2]), ("cycle", [1, 2, 3, 0])):
            assert torch.equal(partners.centered_weights(r, name, 0.375), y - 0.5 * y[match])
            average = partners.centered_weights(r, "average", 0.375) @ g
            assert torch.equal(average, (y - 0.25 * (y[[1, 0, 3, 2]] + y[[3, 2, 1, 0]])) @ g)
            group = []
            for ids in ([0, 1, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1], [2, 3, 0, 1]):
                group.append(partners.centered_weights(r[ids], name, 0.375) @ g[ids])
            assert torch.equal(average, torch.stack(group).mean(0))
    with pytest.raises(ValueError):
        partners.centered_weights(torch.ones(3), "reciprocal", 0.5)


def test_episodes_have_fresh_action_noise_and_identical_sources():
    _, p = read_pairs(ROOT / "results/datasets/matched.jsonl.gz")
    cfg = dict(partners.settings(), steps=2)
    for h, idx, cols, rows, z in partners.schedule(p, 123, cfg):
        assert len(idx) == 24 and z.shape == (h, 96, 7)
        assert np.array_equal(cols[::4], cols[2::4])
        assert np.array_equal(cols[1::4], cols[3::4])
        assert np.array_equal(cols[::4], p[idx, 0])
        assert np.array_equal(cols[3::4], p[idx, 1])
        assert np.equal(rows[::4, None], rows.reshape(-1, 4)).all()
        assert torch.unique(z[0], dim=0).shape == (96, 7)


def test_reject_corrupt_stochastic_records():
    # Four queries of distinct binary coordinates. The last one is unavailable.
    p = np.array([[[0xAAAA, 0xCCCC, 0xF0F0, 0xFF00, 7, 11, 13]] * 2], np.uint32)
    record = dict(
        indices=np.array([[0]]),
        truth=np.array([[0]], np.uint8),
        tests=np.array([[[0, 1, 2, -2]] * 4], np.int8),
        reward=np.zeros((1, 4), np.uint8),
    )
    assert partners.check_trace(record, p, [3]) == 0
    for t, x, err in (
        (0, 7, "padding"),
        (1, 0, "noninformative"),
        (1, -1, "before resolution"),
        (1, -2, "padding"),
        (3, 2, "padding"),
    ):
        modified = {k: v.copy() for k, v in record.items()}
        modified["tests"][0, 2, t] = x
        with pytest.raises(ValueError, match=err):
            partners.check_trace(modified, p, [3])
    record["reward"][0, 0] = 1
    with pytest.raises(ValueError, match="reward"):
        partners.check_trace(record, p, [3])


def test_posthoc_region_and_unchanged_partner_law():
    eligible = []
    for pi in permutations(range(4)):
        if all((i ^ j) in (2, 3) for i, j in enumerate(pi)):
            eligible.append("".join(map(str, pi)))
    assert set(eligible) == set(assignment.ORDER)
    for t in [0.0, 0.125, 0.25]:
        for i in range(4):
            weights = assignment.probabilities(0.75, t)
            assert (
                sum(
                    w
                    for w, pi in zip(weights, assignment.ORDER, strict=True)
                    if int(pi[i]) == i ^ 2
                )
                == 0.75
            )
    with pytest.raises(ValueError):
        assignment.probabilities(0.751, 0.25)
    assert assignment.region((0.0, 0.0, 0.0, 0.0)) == []
    assert assignment.region((1.0, 1.0, -1.0, -1.0)) == [(0.25, 0.75)]
    data = assignment.compute(ROOT / "results/quartet")
    cases = [row for row in data if row["components"]]
    assert len(cases) == 1
    assert (cases[0]["policy"], cases[0]["seed"]) == ("smol", 179)
    assert cases[0]["reciprocal"] > 0 > cases[0]["directed"]


def test_permutation_moments_suffice():
    folder = ROOT / "results/quartet"
    with np.load(folder / "geometry.npz", allow_pickle=False) as z:
        chart = dict(z)
    with np.load(folder / "smol-179.npz", allow_pickle=False) as z:
        a = quartet.summary(chart, z["logits"], z["kernel"])
    assert a[2, 3, 0, 1]["relative_change"] == pytest.approx(-0.08672653761762)
    assert a[3, 2, 1, 0]["relative_change"] == pytest.approx(0.29605603810071)
    assert a[2, 3, 1, 0]["reciprocal"] == 0


def test_bootstrap_preserves_constant_blocks():
    coeffs = np.array([[4, 1, -2], [1, 5, 1], [-2, 1, 3]], float)
    g = np.broadcast_to(coeffs, (len(variance.STEMS), 2, 64, 3, 3))
    boot = variance.bootstrap_gram(g, 100)
    assert boot.shape == (100, 2, 3, 3)
    np.testing.assert_allclose(boot, np.broadcast_to(coeffs, boot.shape))
