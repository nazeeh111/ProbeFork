"""Cross-check every emitted total and numerical column against exact counts."""

import csv
import hashlib
import json
from collections import defaultdict
from fractions import Fraction

from . import ARMS, PREFIX, ROOT, TRAINING, require
from .recursion import MEASURES
from .tables import menus


def _parse(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def _per_name(values, mass):
    return tuple(Fraction(x) / mass + (PREFIX if i == 1 else 0) for i, x in enumerate(values))


def _lookup(report):
    families = defaultdict(list)
    regimes, seeds, means = {}, {}, {}
    for m in menus():
        source = report["conditional"][m.key]
        require((source["n"], source["multiplicity"]) == (m.n, m.multiplicity), "case metadata")
        for name, values in source["totals"].items():
            key = (m.boundary, m.arm, name, m.threshold)
            regimes[key] = m.n, m.multiplicity, _per_name(values, m.n)
    for rule, summary in report["combined"].items():
        masses = summary["population_per_arm"]
        for name, average in summary["per_policy"].items():
            stem, _, last = name.rpartition(":")
            family = stem if last.isdigit() else name
            for arm in (*ARMS, "both"):
                if arm == "both":
                    mass, values = sum(masses.values()), tuple(map(Fraction, average))
                else:
                    mass = masses[arm]
                    values = _per_name(summary["totals"][arm][name], mass)
                seeds[rule, arm, name] = mass, None, values
                families[rule, arm, family].append(values)
        for (boundary, arm, family), vectors in families.items():
            if boundary != rule:
                continue
            numbers = tuple(sum(col) / len(col) for col in zip(*vectors, strict=True))
            means[rule, arm, family] = None, len(vectors), numbers
            if arm == "both":
                require(numbers == tuple(map(Fraction, summary["means"][family])), "model average")
    return {"regimes": regimes, "per_seed": seeds, "policies": means}


def _metrics(root, report):
    sizes = {}
    for group, lookup in _lookup(report).items():
        sizes[group] = len(lookup)
        for row in _parse(root / f"{group}.csv"):
            policy = row["policy"] + (":" + row["seed"] if row.get("seed") else "")
            key = (row["boundary"], row["arm"], policy)
            if group == "regimes":
                key += (int(row["threshold"]),)
            require(key in lookup, f"unexpected or duplicate {group} entry {key}")
            n, factor, expected = lookup.pop(key)
            if n is not None:
                require(int(row["n"]) == n, f"population at {key}")
            if factor is not None:
                field = "occurrences" if group == "regimes" else "models"
                require(int(row[field]) == factor, f"{field} at {key}")
            for metric, value in zip(MEASURES, expected, strict=True):
                require(Fraction(row[metric + "_exact"]) == value, f"fraction at {key}, {metric}")
                require(float(row[metric]) == float(value), f"decimal at {key}, {metric}")
        require(not lookup, f"missing {group} entries")
    return sizes


def _contrasts(root, report, protocol):
    controls = dict(report["combined"]["distance"]["primary"])
    positive = {}
    for row in _parse(root / "contrasts.csv"):
        control = row["control"]
        require(control in controls, "unexpected contrast")
        data = controls.pop(control)
        require(
            (row["boundary"], row["policy"], row["metric"], row["level"])
            == ("distance", "smol", "solved", "0.975"),
            "primary specification",
        )
        require(
            row["exact"] == data["exact"] and row["by_seed"].split() == data["per_seed"],
            f"paired differences against {control}",
        )
        require(float(row["difference"]) == float(Fraction(data["exact"])), "mean difference")
        bounds = list(map(float, (row["lo"], row["hi"])))
        require(
            all(abs(x - y) < 1e-15 for x, y in zip(bounds, data["interval"], strict=True)),
            f"bootstrap interval against {control}",
        )
        counts = tuple(int(row[k]) for k in ("above", "equal", "below"))
        require(counts == tuple(data[k] for k in ("positive", "equal", "negative")), "sign counts")
        positive[control] = data["interval"][0] > 0
        require(row["positive"] == str(positive[control]), "interval decision")
    require(not controls, "missing contrast")
    expected = {
        "generator": 689147,
        "positive_vs": positive,
        "protocol": protocol,
        "resamples": 50000,
        "seeds": json.loads(TRAINING.read_text())["seeds"],
    }
    require(json.loads((root / "decision.json").read_text()) == expected, "decision record")
    return len(positive)


def verify_records(root, report, n_features):
    protocol = hashlib.sha256((ROOT / "experiments/scale/PROTOCOL.md").read_bytes()).hexdigest()
    cases = {}
    for key, data in report["conditional"].items():
        solved, cost = map(Fraction, data["totals"]["oracle"][:2])
        cases[key] = {
            "charges": cost,
            "occurrences": data["multiplicity"],
            "optimal": solved,
            "rows": data["n"],
            "states": data["states"],
        }
    weights = {
        name.removesuffix(".safetensors").replace("-", ":"): digest
        for name, digest in report["weights_sha256"].items()
    }
    expected = {"cases": cases, "features": n_features, "protocol": protocol, "weights": weights}
    actual = json.loads((root / "evaluation.json").read_text())
    require(actual == expected, "evaluation manifest")
    tables = root / "tables"
    sizes = _metrics(tables, report)
    sizes["contrasts"] = _contrasts(tables, report, protocol)
    return sizes
