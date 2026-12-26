"""Exploratory decomposition after the six planned comparisons, using only saved trials."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


STUDY = Path(__file__).resolve().parents[2] / "results/extension"


def decompose(weights):
    """Count a doubleton as one unit and a singleton as lambda units."""
    a, b, c = map(Fraction, weights)
    eta = b+c
    if eta >= 0:
        raise ValueError("expected a decreasing score for doubletons")
    unit, threshold = c/(2*eta), -a/(2*eta)
    mistakes = []
    for names in range(1, 17):
        for double in range(names+1):
            single = names-double
            raw = a+2*b*double+c*(2*double+single)
            if raw != 2*eta*(double+unit*single-threshold):
                raise ValueError("incorrect change of coordinates")
            if (raw > 0) != (names == 1):
                mistakes.append((double, single))
    valid = max(1, unit) < threshold <= 2*min(1, unit)
    if valid != (not mistakes):
        raise ValueError("two-setting certificate mismatch")
    return unit, threshold, mistakes


def diagnose(arrays):
    roster = arrays["roster"].tolist()
    ix = {label: i for i, label in enumerate(roster)}
    columns = arrays["columns"]
    if columns.shape != (640, 2, 7) or len(ix) != len(roster):
        raise ValueError("unexpected test or policy inventory")
    changing = columns[:, 0] != columns[:, 1]
    if not np.all(changing.sum(axis=1) == 1):
        raise ValueError("expected one uncertain sensor")
    sensor = changing.argmax(axis=1)
    trees, code = arrays["actions"], arrays["record"]
    weights = arrays["weights"].tolist()
    result = {}
    for method in ("plan", "sample"):
        for condition in ("fixed", "extended", "circuit"):
            label = f"{method}-{condition}"
            ids = [ix[f"{label}-{s}"] for s in range(27101, 27125)]
            units, cutoffs, errors = zip(*(decompose(weights[j]) for j in ids), strict=True)
            error_bins = Counter(pair for row in errors for pair in row)
            choices = code[:, ids]
            first = trees[:, ids, 0]
            if not np.all((choices & 7) == first[:, :, None]+1):
                raise ValueError("root disagrees with transcript")
            bought = np.zeros_like(choices, dtype=bool)
            for shift in (0, 3, 6):
                bought |= ((choices >> shift) & 7) == sensor[:, None, None]+1
            result[label] = dict(
                lambda_range=[float(min(units)), float(max(units))],
                theta_range=[float(min(cutoffs)), float(max(cutoffs))],
                fixed_domain_pass=sum(1 < x <= 2 for x in cutoffs),
                full_domain_pass=sum(not row for row in errors),
                wrong_cells=[[r, u, count] for (r, u), count in sorted(error_bins.items())],
                distinct_tree_vectors=len({trees[:, j].tobytes() for j in ids}),
                first=int((first == sensor[:, None]).sum()), openings=first.size,
                ever=int(bought.sum()), trajectories=bought.size,
            )
    return result


def main():
    path = STUDY / "deployment.npz"
    receipt = json.loads((STUDY / "evaluation.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["archive"]:
        raise ValueError("deployment changed")
    with np.load(path, allow_pickle=False) as arrays:
        report = diagnose(arrays)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
