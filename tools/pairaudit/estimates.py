"""Score two isolated deployments and resample complete paired systems.

No training or experiment imports. A bootstrap draw consists of the full
Cartesian product of selected optimizer seeds and selected systems.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .cohorts import check

CONTROLS = ("shuffled", "own", "averaged", "initial", "entropy", "rollout", "joint_oracle")
DRAWS = 10000


def outcomes(left, right, cost_left, cost_right, sizes):
    """Work rowwise to preserve the registered cross-instrument correspondence."""
    check(
        left.shape == right.shape == cost_left.shape == cost_right.shape and left.shape[-1] == 16,
        "unaligned episode shapes",
    )
    check(sizes.shape == left.shape[1:], "class sizes")
    both = left & right
    count = both.sum(-1)
    a, b = left.sum(-1), right.sum(-1)
    independent = a * b / 256
    return {
        "both": count / 16,
        "marginal": (a + b) / 32,
        "either": (a + b - count) / 16,
        "identified": (both & (sizes == 1)).sum(-1) / 16,
        "ambiguous": (both & (sizes > 1)).sum(-1) / 16,
        "tests": (cost_left.sum(-1) + cost_right.sum(-1)) / 32,
        "independent": independent,
        "covariance": count / 16 - independent,
    }


@lru_cache(maxsize=2)
def sample_axes(n):
    rng = np.random.Generator(np.random.PCG64(81281))
    seeds = rng.choice(12, size=(DRAWS, 12))
    systems = rng.choice(n, size=(DRAWS, n))
    weights = np.zeros((DRAWS, n), np.float64)
    np.add.at(weights, (np.arange(DRAWS)[:, None], systems), 1)
    return seeds, systems, weights


def statistics(delta, primary):
    check(delta.shape[0] == 12 and delta.shape[1] in (320, 128), "resampling axes")
    seeds, systems, weights = sample_axes(delta.shape[1])
    totals = weights @ delta.T
    resampled = np.take_along_axis(totals, seeds, axis=1).sum(axis=1) / delta.size
    if primary:
        # Independently expand every seed by system draw on the two planned
        # contrasts and check agreement before taking quantiles.
        for start in range(0, DRAWS, 100):
            region = slice(start, start + 100)
            direct = delta[seeds[region, :, None], systems[region, None, :]].mean((1, 2))
            check(np.array_equal(direct, resampled[region]), "raw crossed sample mismatch")
    level = 0.975 if primary else 0.95
    lo, hi = np.percentile(resampled, [1.25, 98.75] if primary else [2.5, 97.5])
    means = delta.mean(axis=1)
    return {
        "systems": delta.shape[1],
        "primary": int(primary),
        "level": level,
        "diff": float(means.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "positive": int((means > 0).sum()),
        "negative": int((means < 0).sum()),
        "by_seed": means.tolist(),
    }


def compare(path, columns, expected):
    """Compare complete keys, counts, all endpoint values and every seed difference."""
    pending = dict(expected)
    largest = 0.0
    with path.open(newline="", encoding="utf-8") as f:
        source = csv.DictReader(f)
        schema = set(columns) | set(next(iter(expected.values())))
        check(
            source.fieldnames
            and set(source.fieldnames) == schema
            and len(source.fieldnames) == len(schema),
            f"bad columns at {path}",
        )
        for row in source:
            key = tuple(row[c] for c in columns)
            check(key in pending, f"extra or duplicate key {key} in {path}")
            values = pending.pop(key)
            for name, want in values.items():
                got = row[name]
                if isinstance(want, str):
                    check(got == want, f"{name} differs for {key} in {path}")
                    continue
                if name == "by_seed":
                    numbers = [float(x) for x in got.split()]
                    check(len(numbers) == 12, "wrong seed count")
                    error = float(np.max(np.abs(np.array(numbers) - want)))
                else:
                    error = float(abs(float(got) - want))
                check(error < 1e-11, f"unreproduced {name} for {key} in {path}")
                largest = max(largest, error)
    check(not pending, f"missing rows at {path}")
    return {"rows": len(expected), "max_absolute_error": largest}


def audit(folder, names, panels):
    groups = defaultdict(list)
    for i, tag in enumerate(names):
        groups[tag.split(":")[0]].append(i)
    policies, seedwise, contrasts, joint = {}, {}, {}, {}
    for name in ("aperture", "signed"):
        three, four = (panels[name, h] for h in (3, 4))
        combined = {k: (three[k] + four[k]) / 2 for k in three}
        for b, measures in (("3", three), ("4", four), ("both", combined)):
            size = measures["both"].shape[1]
            for mode, indices in groups.items():
                summary = {k: float(a[indices].mean()) for k, a in measures.items()}
                policies[name, b, mode] = {"systems": size, "replicates": len(indices), **summary}
                for i in indices:
                    seedwise[name, b, names[i]] = {
                        "systems": size,
                        **{k: float(a[i].mean()) for k, a in measures.items()},
                    }
            for mode in CONTROLS:
                for metric, m in measures.items():
                    focus = (name, b, metric) == ("aperture", "both", "both") and mode in (
                        "own",
                        "shuffled",
                    )
                    delta = m[groups["aligned"]] - m[groups[mode]]
                    contrasts[name, b, "aligned", mode, metric] = statistics(delta, focus)
            if b == "both":
                continue
            for i in range(size):
                best = groups["joint_oracle"][0]
                marginal = groups["marginal_joint"][0]
                joint[name, str(i), b] = {
                    "optimal_intersection": int(measures["both"][best, i] * 16),
                    "individual_best_intersection": int(measures["both"][marginal, i] * 16),
                    "maximum_total": int(measures["marginal"][marginal, i] * 32),
                    "best_total_at_intersection": int(measures["marginal"][best, i] * 32),
                }
    files = {}
    for filename, labels, values in (
        ("policies", ("cohort", "budget", "method"), policies),
        ("seedwise", ("cohort", "budget", "method"), seedwise),
        ("joint", ("cohort", "index", "budget"), joint),
        ("contrasts", ("cohort", "budget", "policy", "control", "metric"), contrasts),
    ):
        files[filename] = compare(folder / "tables" / (filename + ".csv"), labels, values)
    primary = {k[3]: v for k, v in contrasts.items() if v["primary"]}
    check(set(primary) == {"own", "shuffled"} and len(contrasts) == 336, "planned endpoints")
    return {
        "tables": files,
        "primary": primary,
        "replicates": DRAWS,
        "held_out_scores": {
            label: {key[2]: v for key, v in policies.items() if key[:2] == (label, "both")}
            for label in ("aperture", "signed")
        },
        "joint_contrasts": {
            "/".join((k[0], k[1], k[3])): v for k, v in contrasts.items() if k[-1] == "both"
        },
    }
