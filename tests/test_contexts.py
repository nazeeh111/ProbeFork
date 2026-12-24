"""Regression checks for the controlled change of an opening decision."""

from collections import Counter
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from experiments import native
from experiments.contexts import propose, verify

ROOT = Path(__file__).resolve().parents[1]
compiled = pytest.mark.skipif(not native.OBJECT.exists(), reason="run python -m experiments.native")


@compiled
def test_reject_tap_matching_an_output():
    rejected = ROOT / "results/contexts/diagnostics/rejected-51003290.json"
    row = json.loads(rejected.read_text())
    with pytest.raises(ValueError, match="duplicate"):
        verify(row)
    counts = Counter()
    assert propose(row["seed"], 3, 16, 6, counts) is None
    assert counts["duplicate_control"] == 1


@compiled
def test_matched_two_context_design():
    row = propose(51000005, 3, 16, 6, Counter())
    q = verify(row, reference=True)

    def best(values):
        return {j for j, n in enumerate(values[1:]) if n == values[0]}

    assert q[0][0] == q[2][0] and q[1][0] == q[3][0]
    assert not best(q[0]) & best(q[1])
    assert best(q[2]) & best(q[3])
    row["changed"] = (row["changed"] + 1) % 6
    with pytest.raises(ValueError, match="single shared-context change"):
        verify(row)


def test_same_draws_and_different_libraries():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.optimize import by_horizon
    from experiments.train import schedule

    a = np.arange(7 * 2 * 4, dtype=np.uint32).reshape(7, 2, 4)
    b = a + 16
    original = schedule(101, 8, a, 6, 8, (3, 4))
    trial = by_horizon(101, 8, np.stack([a, b]), 6, 8, (3, 4))
    for ref, draw in zip(original, trial, strict=True):
        for i in (0, 2, 3, 4, 5, 6):
            np.testing.assert_array_equal(ref[i], draw[i])
        np.testing.assert_array_equal(draw[1], ref[1] + (16 if draw[3] == 4 else 0))


def test_shared_seed_stratified_resampling():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.curriculum import estimate

    inputs = np.array([[2.0, 1.0], [3.0, 0.0], [0.5, 1.5]])
    parts = [inputs, inputs[:, :1] + 2]
    output = estimate(parts, draws=200, seed=100)
    rng = np.random.default_rng(100)
    seeds = rng.integers(3, size=(200, 3))
    raw = np.zeros(200)
    for x in parts:
        ids = rng.integers(x.shape[1], size=(200, x.shape[1]))
        raw += (
            np.asarray(
                [part[i][:, j].mean() for part, i, j in zip([x] * 200, seeds, ids, strict=True)]
            )
            / 2
        )
    np.testing.assert_allclose([output["lo"], output["hi"]], np.quantile(raw, [0.025, 0.975]))
    assert output["systems"] == 3 and output["seeds"] == 3
    with pytest.raises(ValueError):
        estimate([np.full((3, 1), np.nan)], draws=10)


def test_nonparametric_balance_does_not_hide_orientation_error():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.curriculum import check_orientation

    row = {
        "n": 16,
        "slot": 1,
        "changed": 0,
        "contexts": {
            role: {
                "columns": {
                    "base": [0x00FF],
                    **{name: [0x00FF, 0x0555] for name in ("left", "right", "control")},
                }
            }
            for role in ("split", "shared")
        },
    }
    check_orientation(row)
    row["contexts"]["shared"]["columns"]["base"][0] ^= 0xFFFF
    with pytest.raises(ValueError, match="replacement orientation"):
        check_orientation(row)
    row["contexts"]["shared"]["columns"]["base"][0] ^= 0xFFFF
    row["contexts"]["split"]["columns"]["control"][1] ^= 0xFFFF
    with pytest.raises(ValueError, match="tap orientation"):
        check_orientation(row)
