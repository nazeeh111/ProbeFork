"""Six prespecified Extended-minus comparisons on complete paired instruments."""

import numpy as np

from tools.structurecheck import METHODS, SEEDS, equal, fingerprint, require
from tools.structurecheck.inference import TOLERANCE, sample

COMPARATORS = ("fixed", "circuit", "projected")
TOTAL = 64 * len(SEEDS) * 320


def flags(lo, hi, comparator):
    require(lo <= hi, "reversed interval")
    return {
        "excludes_zero": bool(lo > 0 or hi < 0),
        "inside_tolerance": bool(-TOLERANCE < lo and hi < TOLERANCE)
        if comparator == "circuit"
        else None,
    }


def differences(run):
    """Return optimizer, comparison, seed, pair, and trial in that order."""
    outcomes = run["specimen"]
    n = len(outcomes) // 2
    index = {label: j for j, label in enumerate(run["roster"])}
    require(len(index) == len(run["roster"]), "duplicate label")

    def block(group):
        ids = [index[f"{group}-{s}"] for s in SEEDS]
        worlds = outcomes[:, ids, :].transpose(1, 0, 2)
        return worlds.reshape(len(ids), n, 64).astype(np.int8)

    delta = []
    for method in METHODS:
        target = block(f"{method}-extended")
        refs = [block(f"{method}-fixed"), block(f"{method}-circuit"), block("projected")]
        delta.append([target - ref for ref in refs])
    return np.array(delta)


def limits(draws):
    """Interpolate the order statistics on the integer scale, then divide once."""
    ordered = np.sort(np.rint(draws * TOTAL).astype(np.int64), axis=0)
    bounds = []
    for numerator in (1, 239):
        k, part = divmod((len(draws) - 1) * numerator, 240)
        bounds.append(((240 - part) * ordered[k] + part * ordered[k + 1]) / (240 * TOTAL))
    return np.stack(bounds)


def estimates(delta, units, bounds):
    report = {}
    for m, method in enumerate(METHODS):
        report[method] = {}
        for c, comparator in enumerate(COMPARATORS):
            per_seed = units[m, c].sum(axis=1)
            world = delta[m, c]
            gained = (world > 0).sum(axis=(1, 2))
            lost = (world < 0).sum(axis=(1, 2))
            equal(gained - lost, per_seed, method, comparator)
            lo, hi = bounds[:, m, c]
            report[method][comparator] = {
                "effect": float(per_seed.sum() / TOTAL),
                "lower": float(lo),
                "upper": float(hi),
                "per_seed": per_seed.tolist(),
                "positive_seeds": int((per_seed > 0).sum()),
                "negative_seeds": int((per_seed < 0).sum()),
                "tied_seeds": int((per_seed == 0).sum()),
                "gained": int(gained.sum()),
                "lost": int(lost.sum()),
                "worlds_gained": gained.tolist(),
                "worlds_lost": lost.tolist(),
                "pairs_gained": (units[m, c] > 0).sum(axis=1).tolist(),
                "pairs_lost": (units[m, c] < 0).sum(axis=1).tolist(),
                "pairs_tied": (units[m, c] == 0).sum(axis=1).tolist(),
                "net_better": int((units[m, c].sum(axis=0) > 0).sum()),
                "net_worse": int((units[m, c].sum(axis=0) < 0).sum()),
                **flags(lo, hi, comparator),
            }
    return report


def infer(run):
    delta = differences(run)
    require(delta.shape == (2, 3, 24, 320, 64), "dimensions")
    units = delta.sum(axis=-1, dtype=np.int16)
    rng = np.random.default_rng(261422)
    seeds = rng.integers(24, size=(20000, 24), dtype=np.int64)
    pairs = rng.integers(320, size=(20000, 320), dtype=np.int64)
    draws = sample(units, seeds, pairs)
    bounds = limits(draws)
    arrays = {
        "seeds": seeds,
        "pairs": pairs,
        "effects": units / 64,
        "draws": draws,
        "endpoints": bounds,
    }
    return arrays, {
        "contrasts": estimates(delta, units, bounds),
        "arrays": fingerprint(arrays),
        "tolerance": TOLERANCE,
        "seeds": list(SEEDS),
    }
