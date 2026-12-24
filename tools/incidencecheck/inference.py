"""Reconstruct planned equal-weight contrasts and crossed resampling in integer counts."""

from __future__ import annotations

import numpy as np

from . import require
from .fit import SEEDS

BASES = ("initial", "own", "pooled")


def units(budgets):
    """Return three contrasts on the 64 truth/arm/budget observations per system."""
    shots = []
    for b in (3, 4):
        for a in budgets[b]:
            counts = 16 * a["success"][: 4 * len(SEEDS)]
            require(
                counts.shape == (64, 320) and np.array_equal(counts, counts.astype(np.int16)),
                "source scores for planned contrasts",
            )
            shots.append(counts.reshape(len(SEEDS), 4, 320).astype(np.int16))
    total = np.stack(shots).sum(0, dtype=np.int16)
    return np.stack([total[:, 1] - total[:, i] for i in (0, 2, 3)])


def bands(delta):
    """Draw separate row and column samples and sum their Cartesian product.

    All model contrasts use the very same integer selections. A block only
    controls working memory. Draw all seeds before drawing any systems.
    """
    require(delta.shape == (3, 16, 320) and np.abs(delta).max() <= 64, "paired count range")
    delta = delta.astype(np.int16)
    repeats = 30000
    rng = np.random.Generator(np.random.PCG64(973151))
    chosen = rng.integers(16, size=(repeats, 16))
    sums = np.empty((3, repeats), dtype=np.int32)
    for start in range(0, repeats, 256):
        span = slice(start, start + 256)
        seed_sum = delta[:, chosen[span]].sum(2, dtype=np.int16)
        systems = rng.integers(320, size=seed_sum.shape[1:])
        selected = np.take_along_axis(seed_sum, systems[None], axis=2)
        sums[:, span] = selected.sum(2, dtype=np.int32)
    sums.sort(axis=1)
    bounds = []
    for p in (1, 119):
        j, remainder = divmod((repeats - 1) * p, 120)
        numerator = (120 - remainder) * sums[:, j] + remainder * sums[:, j + 1]
        bounds.append(numerator / (120 * 64 * 16 * 320))
    return np.stack(bounds, axis=1)


def contrasts(budgets):
    raw = units(budgets)
    confidence = bands(raw)
    seed = raw.sum(2) / (64 * 320)
    return {
        name: {
            "estimate": float(values.sum() / (64 * 16 * 320)),
            "interval": [float(x) for x in bounds],
            "seedwise": diff.tolist(),
            "positive": int((diff > 0).sum()),
            "negative": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
        }
        for name, values, bounds, diff in zip(BASES, raw, confidence, seed, strict=True)
    }


def calibrate():
    """Use separable synthetic effects with directly computable sampled means."""
    row = np.arange(16) - 8
    col = np.arange(320) % 13 - 6
    x = np.outer(row, np.ones_like(col))
    y = np.outer(np.ones_like(row), col)
    got = bands(np.stack([x, y, x * y]))
    rng = np.random.default_rng(973151)
    left = rng.choice(row, size=(30000, 16)).mean(1)
    right = rng.choice(col, size=(30000, 320)).mean(1)
    ref = np.vstack([left, right, left * right]) / 64
    want = np.quantile(ref, [1 / 120, 119 / 120], axis=1).T
    np.testing.assert_allclose(got, want, atol=1e-15, rtol=0)


if __name__ == "__main__":
    calibrate()
    print("Three separable crossed-bootstrap checks passed.")
