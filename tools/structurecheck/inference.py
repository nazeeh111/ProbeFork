"""Paired world differences and crossed intervals without fitting or sampling policies."""

import numpy as np

from . import METHODS, POPULATIONS, SEEDS, fingerprint, require

CONTRASTS = ("shuffle", "iid", "fixed", "iid_copy_interaction")
TOLERANCE = 1 / 512


def differences(runs):
    """Return signed units by optimizer, comparison, seed, instrument and world."""
    m, t, s = len(METHODS), len(POPULATIONS), len(SEEDS)

    def cells(run):
        wins = run["specimen"][:, : m * t * s, :].astype(np.int8)
        pairs = wins.shape[0] // 2
        aligned = wins.reshape(pairs, 2, m, t, s, 32).transpose(2, 3, 4, 0, 1, 5)
        return aligned.reshape(m, t, s, pairs, 64)

    once, twice = map(cells, runs)
    main = once[:, 1:] - once[:, :1]
    change = twice[:, 2] - twice[:, 0] - main[:, 1]
    return np.concatenate([main, change[:, None]], axis=1)


def weights(matrix):
    rows, width = matrix.shape
    ids = matrix + np.arange(rows)[:, None] * width
    return np.bincount(ids.ravel(), minlength=rows * width).reshape(rows, width)


def sample(units, seeds, pairs, batch=256):
    """Reconstruct Cartesian products via multiplicities, using exact small integers."""
    m, t, s, n = units.shape
    require(seeds.shape == (len(pairs), s) and pairs.shape[1] == n, "resampling axes")
    base = units.transpose(2, 0, 1, 3).reshape(s, -1).astype(np.float64)
    out = np.empty((len(seeds), m, t), dtype=np.float64)
    for j in range(0, len(seeds), batch):
        block = slice(j, j + batch)
        terms = (weights(seeds[block]) @ base).reshape(-1, m, t, n)
        out[block] = np.einsum("bmtp,bp->bmt", terms, weights(pairs[block]))
    require(np.array_equal(out, np.rint(out)), "noninteger resampled totals")
    return out / (64 * s * n)


def endpoints(draws):
    # Positions in the sorted sample are (N-1)/320 and 319*(N-1)/320.
    ordered = np.sort(draws, axis=0)
    bounds = []
    for tail in (1, 319):
        k, part = divmod((len(ordered) - 1) * tail, 320)
        bounds.append(((320 - part) * ordered[k] + part * ordered[k + 1]) / 320)
    return np.stack(bounds)


def decisions(low, high, interaction):
    require(np.all(low <= high), "reversed interval")
    return {
        "excludes_zero": bool(low > 0 or high < 0),
        "inside_tolerance": None if interaction else bool(-TOLERANCE <= low and high <= TOLERANCE),
    }


def comparisons(deltas, units, bounds):
    entries = {}
    for m, method in enumerate(METHODS):
        entries[method] = {}
        for c, label in enumerate(CONTRASTS):
            world = deltas[m, c]
            pair = units[m, c]
            lo, hi = bounds[:, m, c]
            # Count systems by net change, and signed trial changes separately.
            # An interaction can have magnitude two, so retain all five bins.
            histogram = {str(k): (world == k).sum(axis=(1, 2)).tolist() for k in range(-2, 3)}
            entries[method][label] = dict(
                effect=float(pair.mean() / 64),
                lower=float(lo),
                upper=float(hi),
                per_seed=pair.sum(axis=1).tolist(),
                pairs_gained=(pair > 0).sum(axis=1).tolist(),
                pairs_lost=(pair < 0).sum(axis=1).tolist(),
                worlds_gained=(world > 0).sum(axis=(1, 2)).tolist(),
                worlds_lost=(world < 0).sum(axis=(1, 2)).tolist(),
                world_histogram=histogram,
                **decisions(lo, hi, c == 3),
            )
    return entries


def inference(runs):
    delta = differences(runs)
    units = delta.sum(axis=-1, dtype=np.int16)
    require(units.shape == (2, 4, 24, 320), "contrast dimensions")
    rng = np.random.default_rng(261413)
    seeds = rng.integers(24, size=(20000, 24), dtype=np.int64)
    pairs = rng.integers(320, size=(20000, 320), dtype=np.int64)
    draws = sample(units, seeds, pairs)
    bounds = endpoints(draws)
    arrays = {
        "seeds": seeds,
        "pairs": pairs,
        "effects": units / 64,
        "draws": draws,
        "endpoints": bounds,
    }
    report = {
        "contrasts": comparisons(delta, units, bounds),
        "arrays": fingerprint(arrays),
        "tolerance": TOLERANCE,
        "seeds": list(SEEDS),
    }
    return arrays, report
