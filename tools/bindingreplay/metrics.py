"""Exact conditional rates and paired percentile calculations by optimization seed."""

from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
from math import lcm

import numpy as np

from . import SEEDS, require

FIELDS = ("success", "opening", "tests", "switch", "both")


def scores(group, trace):
    """Average over the common order and both arms, then use ordered-pair weights."""
    first, hits, paid, forced = trace.transpose(2, 0, 1)
    opt = group.forced.max(axis=1)
    require((hits <= forced).all() and (forced <= opt[:, None]).all(), "unreachable payoff")
    correct = forced == opt[:, None]
    den = int(first.shape[1] * group.weights.sum())

    def weighted(outcome, rows):
        sums = outcome.sum(axis=-1, dtype=np.int64)
        return Q(int(sums @ group.weights), den * rows)

    def pool(x):
        return weighted(x[::2].astype(np.int16) + x[1::2], 2 * group.n)

    return {
        "success": pool(hits),
        "opening": pool(forced),
        "tests": pool(paid),
        "switch": weighted(first[::2] != first[1::2], 1),
        "both": weighted(correct[::2] & correct[1::2], 1),
    }


def average(records, weights):
    denominator = sum(weights)
    return {
        k: sum(d[k] * v for d, v in zip(records, weights, strict=True)) / denominator
        for k in FIELDS
    }


def across_sizes(parts, populations, cohort):
    keys = list(parts[cohort[0]])
    require(all(list(parts[n]) == keys for n in cohort), "method lists disagree")
    return {
        k: average([parts[n][k] for n in cohort], [populations[n] for n in cohort]) for k in keys
    }


@cache
def bootstrap():
    """For 16 equiprobable bins use the top four bits of successive 32-bit words."""
    raw = np.random.PCG64(240327).random_raw(400000)
    ids = np.column_stack(((raw >> np.uint64(28)) & 15, raw >> np.uint64(60)))
    indices = ids.reshape(50000, 16).astype(np.uint8)
    # Check compatibility with the exact shape and dtype in the written plan.
    literal = np.random.default_rng(240327).integers(0, 16, (50000, 16))
    require(np.array_equal(indices, literal), "bootstrap stream changed")
    return indices


def percentile(sorted_sums, denominator, quantile):
    point = quantile * (len(sorted_sums) - 1)
    i, remainder = divmod(point.numerator, point.denominator)
    low = Q(int(sorted_sums[i]), denominator)
    if not remainder:
        return low
    high = Q(int(sorted_sums[i + 1]), denominator)
    return low + (high - low) * Q(remainder, point.denominator)


def effect(deltas, *, primary):
    """No policy or contrast enters a resampled row more than its seed multiplicity."""
    require(len(deltas) == 16 and all(type(x) is Q for x in deltas), "seed panel")
    base = lcm(*(x.denominator for x in deltas))
    values = [int(v * base) for v in deltas]
    require(16 * max(map(abs, values)) < 1 << 63, "integer overflow")
    totals = np.sort(np.array(values, np.int64)[bootstrap()].sum(axis=1))
    q = Q(1, 160) if primary else Q(1, 40)
    low, high = [percentile(totals, 16 * base, t) for t in (q, 1 - q)]
    return {
        "deltas": [str(x) for x in deltas],
        "mean": str(sum(deltas) / 16),
        "low": str(low),
        "high": str(high),
        "positive": sum(x > 0 for x in deltas),
        "ties": deltas.count(0),
        "negative": sum(x < 0 for x in deltas),
        "coverage": str(1 - 2 * q),
        "above_zero": low > 0,
    }


def contrasts(table):
    def success(mode, seed):
        if mode == "shared":
            return table[mode]["success"]
        view = mode if mode in ("total", "marginal") else "joint"
        return table[f"{mode}:{seed}:{view}"]["success"]

    report = {}
    for left, right in (
        ("joint", "shared"),
        ("joint", "marginal"),
        ("joint", "total"),
        ("joint", "initial"),
        ("partner", "sampled"),
    ):
        differences = [success(left, seed) - success(right, seed) for seed in SEEDS]
        report[left + "-" + right] = effect(differences, primary=left == "joint")
    return {"stream": sha256(bootstrap().tobytes()).hexdigest(), "effects": report}
