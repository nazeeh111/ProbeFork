"""Weight every prefix by its residual population and resample only training seeds."""

import json
from collections import defaultdict
from fractions import Fraction

import numpy as np

from . import ARMS, BOUNDARIES, PREFIX, TRAINING, require
from .tables import GLOBAL


def text_values(values):
    return [str(x) for x in values]


def _averages(samples):
    return tuple(sum(values, Fraction()) / len(samples) for values in zip(*samples, strict=True))


def _family(label):
    name, _, seed = label.rpartition(":")
    return name if seed.isdigit() else label


def _contrasts(averaged):
    seeds = json.loads(TRAINING.read_text())["seeds"]
    require(len(seeds) == 12, "training seeds")
    draws = np.random.default_rng(689147).integers(0, 12, (50000, 12))
    result = {}
    for control in ("smol_init", "smol_standard"):
        changes = [averaged[f"smol:{i}"][0] - averaged[f"{control}:{i}"][0] for i in seeds]
        d = np.array(changes, dtype=np.float64)
        sampled = d[draws].mean(axis=1)
        quantiles = np.quantile(sampled, [0.0125, 0.9875], method="linear")
        result[control] = {
            "exact": str(sum(changes) / len(seeds)),
            "per_seed": text_values(changes),
            "interval": quantiles.tolist(),
            "positive": sum(x > 0 for x in changes),
            "negative": sum(x < 0 for x in changes),
            "equal": sum(x == 0 for x in changes),
        }
    return result


def summarize(names, cases):
    combined = {}
    for rule in BOUNDARIES:
        by_arm = {}
        masses = {}
        for i, arm in enumerate(ARMS):
            selected = [(m, totals) for m, totals in cases if (m.boundary, m.arm) == (rule, arm)]
            require(len(selected) == 6, "regime coverage")
            mass = sum(m.n * m.multiplicity for m, _ in selected)
            require(mass == GLOBAL[rule][0], "binomial population")
            weighted = {}
            for p, name in enumerate(names):
                vectors = [(m.multiplicity, totals[p]) for m, totals in selected]
                weighted[name] = tuple(
                    sum(w * values[j] for w, values in vectors) for j in range(4)
                )
            require(weighted["oracle"][0] == GLOBAL[rule][i + 1], "binomial optimum")
            by_arm[arm] = weighted
            masses[arm] = mass

        averages = {}
        families = defaultdict(list)
        for name in names:
            metrics = _averages([tuple(x / masses[arm] for x in by_arm[arm][name]) for arm in ARMS])
            # Only purchase counts include the common prefix in the normalized report.
            adjusted = (metrics[0], PREFIX + metrics[1], *metrics[2:])
            averages[name] = adjusted
            families[_family(name)].append(adjusted)
        combined[rule] = {
            "population_per_arm": masses,
            "totals": {
                arm: {k: text_values(v) for k, v in rows.items()} for arm, rows in by_arm.items()
            },
            "per_policy": {k: text_values(v) for k, v in averages.items()},
            "means": {k: text_values(_averages(v)) for k, v in families.items()},
        }
        if rule == "distance":
            combined[rule]["primary"] = _contrasts(averages)
    return combined
