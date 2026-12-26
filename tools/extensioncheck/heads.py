"""Read original fits, recover the visible coordinates, and test all Fixed cells."""

from fractions import Fraction
from math import tanh

import numpy as np

from tools.refinecheck.search import Head
from tools.structurecheck import METHODS, POPULATIONS, SEEDS, SOURCES, digest, require
from tools.structurecheck.decisions import load_models

from . import GROUPS, SOURCE, read_json
from .systems import PREVIOUS


def project(head, label):
    a, b, c = head.weights
    # Exact input ratios followed by one rounding recover the binary64 sum.
    eta = float(Fraction(b) + Fraction(c))
    return Head.make(label, (a, -eta, 2 * eta))


def fixed_discrepancy(before, after):
    """Verify the rational map and measure actual binary64 per-world preferences."""
    a, b, c = map(Fraction, before.weights)
    eta = b + c
    x, y, z = map(Fraction, after.weights)
    require(x == a and 2 * y + z == 0 and -y == float(eta), "projection", before.label)

    def score(head, s):
        u, v, w = head.weights
        return 3 * tanh(4 * (u * (1 / s) + v + w))

    deviations = []
    for n in range(1, 17):
        s = 2 * n
        original = a + 2 * b * (s - n) + c * s
        exact = a - 2 * eta * (s - n) + 2 * eta * s
        require(original == exact == a + 2 * eta * n, "Fixed identity", before.label, n)
        deviations.append(abs(score(before, s) - score(after, s)))
    return max(deviations)


def drift(before, start, gradients):
    """Keep finite precision differences visible even at numerical noise levels."""
    _, b, c = before.weights
    _, p, q = start.weights
    row = {}
    for name in ("first", "last"):
        vector = gradients[name]
        require(vector.shape == (3,) and vector.dtype == np.float64, "gradient layout")
        require(np.isfinite(vector).all(), "gradient values")
        row[name] = abs(float(vector[1]) - float(vector[2]))
    row["difference"] = abs((b - c) - (p - q))
    row["difference_exact"] = float(abs(Fraction(b) - Fraction(c) - Fraction(p) + Fraction(q)))
    return row


def inventory():
    closure = read_json(SOURCE / "fitted.json")
    roster = {f"{m}-{t}-{s}" for m in METHODS for t in POPULATIONS for s in SEEDS}
    require(set(closure["files"]) == roster, "incomplete source fits")
    require(closure["protocol"] == SOURCES["structure/PROTOCOL.md"], "source protocol")
    require(closure["training"] == digest(SOURCE / "data/training.json"), "source catalog")
    require(
        read_json(SOURCE / "data/training.json")["input"] == PREVIOUS["inputs.npz"],
        "source fits and independently checked input banks differ",
    )
    for label in sorted(roster):
        path = SOURCE / f"reports/{label}.json"
        require(digest(path) == closure["files"][label], "source report", label)
        report = read_json(path)
        config = report["config"]
        require(
            f"{config['method']}-{config['pool']}-{config['seed']}" == label
            and config["inputs"] == closure["training"]
            and config["protocol"] == closure["protocol"]
            and config["steps"] == 384
            and config["batch"] == 32,
            "fit settings",
            label,
        )
        for key in ("fit", "training"):
            require(digest(SOURCE / f"{key}/{label}.npz") == report[key], key, label)
    return digest(SOURCE / "fitted.json")


def arrange(models):
    by_name = {head.label: head for head in models}
    replacements = {"projected": "initial", **{f"{m}-extended": f"{m}-fixed" for m in METHODS}}
    for seed in SEEDS:
        for target, source in replacements.items():
            label = f"{target}-{seed}"
            by_name[label] = project(by_name[f"{source}-{seed}"], label)
    return [by_name[f"{group}-{s}"] for group in GROUPS[:-2] for s in SEEDS] + [
        by_name["hand"],
        by_name["flat"],
    ]


def recover():
    provenance = inventory()
    models = arrange(load_models(SOURCE / "fit"))
    by_name = {head.label: head for head in models}
    fixed, starts = {}, {}
    for seed in SEEDS:
        initial = by_name[f"initial-{seed}"]
        starts[initial.label] = fixed_discrepancy(initial, by_name[f"projected-{seed}"])
        for method in METHODS:
            before = by_name[f"{method}-fixed-{seed}"]
            after = by_name[f"{method}-extended-{seed}"]
            with np.load(SOURCE / f"training/{before.label}.npz", allow_pickle=False) as trace:
                fixed[before.label] = {
                    **drift(before, initial, trace),
                    "score": fixed_discrepancy(before, after),
                }
    require(len(fixed) == 48 and len(starts) == 24 and len(by_name) == 194, "roster")
    return models, {
        "source": provenance,
        "fixed": fixed,
        "maxima": {key: max(r[key] for r in fixed.values()) for key in next(iter(fixed.values()))},
        "initial_score": starts,
        "max_initial_score": max(starts.values()),
        "rational_checks": {"fixed": 16 * len(fixed), "initial": 16 * len(starts)},
    }
