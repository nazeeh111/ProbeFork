"""Compare two completed independent replays to the archived temperature results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .crossed import multiplicities
from .records import BASE, POLICIES, ROOT, Inputs, check
from .scores import DOMAINS, GRID, fit_table

FOLDER = ROOT / BASE
LABELS = (
    "raw_minus_matched",
    "circuit_random_minus_matched",
    "optical_random_minus_matched",
    "interaction",
)

# Tolerances fixed in the replay README.
TOL = 2e-12
SCALE_TOL = 2e-14
FROZEN = (
    "__init__.py",
    "__main__.py",
    "crossed.py",
    "records.py",
    "scores.py",
    "frequencies.py",
    "test_replay.py",
    "test_frequencies.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(mapping):
    blob = json.dumps(mapping, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def keyed(rows, *fields):
    """A missing row must not be hidden by a second copy of another row."""
    table = {}
    for row in rows:
        check(None not in row, "extra CSV field")
        key = tuple(row[f] for f in fields)
        check(key not in table, f"duplicate {key}")
        table[key] = row
    return table


def limits(draws, denominator):
    """Interpolate the two symmetric order statistics using integer ranks."""
    ordered = np.sort(draws, axis=0)
    index, remainder = divmod(len(draws) - 1, denominator)

    def bound(x):
        return x[index] + (x[index + 1] - x[index]) * (remainder / denominator)

    return np.stack([bound(ordered), bound(ordered[::-1])], axis=-1)


def direction(low, high):
    return "positive" if low > 0 else "negative" if high < 0 else "inconclusive"


class Audit:
    def __init__(self):
        self.maxima = {}

    def compare(self, field, expected, reported, tol=0, *, group=None):
        a, b = np.asarray(expected), np.asarray(reported)
        check(a.shape == b.shape, f"{field}: shapes {a.shape} vs {b.shape}")
        if group is None:
            check(np.array_equal(a, b), f"{field}: discrete mismatch")
            return
        check(np.isfinite(a) & np.isfinite(b), f"{field}: non-finite entry")
        error = np.abs(a - b)
        self.maxima[group] = max(self.maxima.get(group, 0.0), float(error.max()))
        if np.any(error > tol):
            pos = np.unravel_index(np.argmax(error - tol), error.shape)
            raise ValueError(f"{field}{pos}: expected {a[pos]}, found {b[pos]}")


def validate_replays(audit, primary, secondary):
    """Bind both replays to the same raw inputs and compare overlapping refits."""
    p = json.loads((primary / "replay.json").read_bytes())
    s = json.loads((secondary / "frequencies.json").read_bytes())
    code = {f: digest(Path(__file__).with_name(f)) for f in FROZEN}
    for f, h in code.items():
        check(p["code"][f] == s["code"][f] == h, "checker changed: " + f)
    inputs = p["inputs"] | s["inputs"]
    for f, h in inputs.items():
        check(p["inputs"].get(f, h) == digest(ROOT / f) == h, "input changed: " + f)
    for f in ("metrics.jsonl", "samples.npz"):
        check(digest(primary / f) == p["outputs"][f], "primary replay changed: " + f)
    check(digest(secondary / "samples.npz") == s["samples"], "secondary samples changed")
    with np.load(primary / "samples.npz", allow_pickle=False) as data:
        live = dict(data)
    with np.load(secondary / "samples.npz", allow_pickle=False) as data:
        adjusted = dict(data)
    check(live["refitted"].shape == (20000, 4), "primary draws")
    check(adjusted["change"].shape == (20000,), "secondary draws")
    audit.compare("shared refits", live["choices"][:, :, :2], adjusted["choices"][:, :, :2, 0])
    audit.compare(
        "98.75% ranks",
        limits(live["refitted"], 160),
        [[r["low"], r["high"]] for r in p["intervals"]],
        TOL,
        group="rank_interpolation",
    )
    audit.compare(
        "95% ranks", limits(adjusted["change"], 40), s["interval"], TOL, group="rank_interpolation"
    )
    return p, s, live, adjusted, fingerprint(code), fingerprint(inputs)


def metric_values(row):
    c, n = row["counts"], row["n"]
    return {
        "brier": row["brier"],
        "nll": row["nll"],
        "ece": row["ece"],
        "mean_cost": row["mean_charge"],
        "accuracy": row["accuracy"],
        "mean_confidence": sum(row["bins"]["mass"]) / n,
        "trials": n,
        "purchases": c["charge"],
        "correct": c["correct"],
        "exact_set": n - c["wrong_set"],
        "accepted": c["accepted"],
        "positives": c["positive"],
        "unsupported": c["unsupported_verdict"],
        "invalid_positive": c["invalid_positive"],
        "missed": c["missed_positive"],
        "confident": c["confident"],
        "confident_errors": c["confident_errors"],
        "confident_invalid": c["confident"] - c["confident_accepted"],
        "confident_positives": c["confident_positive"],
        "confident_unsupported": c["confident_unsupported_verdict"],
        "confident_invalid_positive": c["confident_invalid_positive"],
        "confident_refusals": c["confident_refusal"],
        "confident_missed": c["confident_missed_positive"],
    }


def compare_table(audit, name, rows, *keys):
    """Match by identifiers, then compare every scalar in every column."""
    with (FOLDER / "tables" / (name + ".csv")).open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        check(sorted(reader.fieldnames) == sorted(rows[0]), f"{name}: column labels")
        found = keyed(reader, *keys)
    wanted = keyed(rows, *keys)
    check(wanted.keys() == found.keys(), f"{name}: row identifiers")
    for field in sorted(rows[0].keys() - set(keys)):
        a = np.array([r[field] for r in rows])
        b = np.array([found[k][field] for k in wanted], dtype=a.dtype)
        label = name + "." + field
        if field == "confidence_sum":
            denom = np.maximum(1, [r["total"] for r in rows])
            audit.compare(label, a, b, TOL * denom, group="bin_sums")
            audit.maxima["bin_sums_per_history"] = float((np.abs(a - b) / denom).max())
        elif field in ("temperature", "original", "adjusted"):
            audit.compare(label, a, b, SCALE_TOL, group="temperatures")
        elif a.dtype.kind == "f":
            audit.compare(label, a, b, TOL, group=name)
        else:
            audit.compare(label, a, b)
    if name == "contrasts":
        for k, row in wanted.items():
            observed = direction(float(found[k]["low"]), float(found[k]["high"]))
            check(direction(row["low"], row["high"]) == observed, f"interval direction {k}")
    return len(rows)


def compare_fits(audit, p, live):
    inputs = Inputs()
    archived = json.loads((FOLDER / "scales.json").read_bytes())
    audit.compare("calibration domains", DOMAINS, archived["domains"])
    audit.compare("policies", POLICIES, archived["policies"])
    audit.compare("seeds", inputs.seeds, archived["seeds"])
    audit.compare(
        "historical", inputs.original, archived["historical"], SCALE_TOL, group="temperatures"
    )
    with np.load(FOLDER / "fitting.npz", allow_pickle=False) as f:
        nll = f["nll"]
        audit.compare("grid", GRID, f["grid"], SCALE_TOL, group="temperatures")
    # The independent replay retains only the winning objectives. Rebuild the
    # complete per-system curves from the raw calibration records for this check.
    curves = np.stack([fit_table(inputs.archive(d)) for d in DOMAINS])
    audit.compare("per-system NLL", curves, nll, TOL, group="fitting_nll")
    fits = keyed(p["fits"], "cohort", "policy", "seed")
    check(len(fits) == 96, "number of fitted scales")
    ordered = [
        fits[d, policy, seed] for d in DOMAINS for policy in POLICIES for seed in inputs.seeds
    ]
    loss = nll.mean(axis=-2)
    audit.compare("grid indices", [r["index"] for r in ordered], loss.argmin(-1).ravel())
    audit.compare(
        "optima", [r["nll"] for r in ordered], loss.min(-1).ravel(), TOL, group="fitting_nll"
    )
    scales = np.array([r["temperature"] for r in ordered]).reshape(loss.shape[:-1])
    audit.compare("fitted", scales, archived["fitted"], SCALE_TOL, group="temperatures")
    # Derive unpublished optical/random refit indices from the archived
    # objectives and the draws verified by both independent replays.
    with np.load(FOLDER / "bootstrap.npz", allow_pickle=False) as data:
        weight = multiplicities(data["fit_optics"])
    for i, panel in enumerate(nll[1, 1]):
        audit.compare("optical refits", live["choices"][:, i, 2], (weight @ panel).argmin(-1))
    temperatures = {
        ("historical", seed): float(t)
        for seed, t in zip(inputs.seeds, inputs.original, strict=True)
    }
    for seed in inputs.seeds:
        temperatures["fixed", seed] = 1.5
        temperatures["unit", seed] = 1.0
    for (d, policy, seed), row in fits.items():
        temperatures[d.removeprefix("fit_") + "_" + policy, seed] = row["temperature"]
    return temperatures, curves.size, sum(r["index"] in (0, len(GRID) - 1) for r in ordered)


def compare_metrics(audit, primary, s, temperatures):
    summary, per_seed, bins, standardized = [], [], [], []
    for line in (primary / "metrics.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        method = r["scale"].removeprefix("fit_").replace("/", "_")
        method = "historical" if method == "original" else method
        tags = {"cohort": r["cohort"], "policy": r["policy"], "calibration": method}
        values = metric_values(r)
        if (seed := r["seed"]) is not None:
            per_seed.append(
                dict(**tags, seed=str(seed), temperature=temperatures[method, seed], **values)
            )
            continue
        summary.append(dict(**tags, **values))
        if r["cohort"] == "optics" and r["policy"] == "smol":
            standardized.append(dict(calibration=method, **values))
        b = r["bins"]
        for i in range(10):
            bins.append(
                dict(
                    **tags,
                    bin=str(i),
                    total=b["n"][i],
                    correct=b["correct"][i],
                    confidence_sum=b["mass"][i],
                )
            )
    for name, rows in s["metrics"].items():
        method = name.replace("standard/", "standardized_").replace("fixed_2", "fixed_two")
        (pooled,) = (r for r in rows if r["seed"] is None)
        standardized.append(dict(calibration=method, **metric_values(pooled)))
    keys = ("cohort", "policy", "calibration")
    return {
        "summary": compare_table(audit, "summary", summary, *keys),
        "per_seed": compare_table(audit, "per_seed", per_seed, *keys, "seed"),
        "bins": compare_table(audit, "bins", bins, *keys, "bin"),
        "standardized": compare_table(audit, "standardized", standardized, "calibration"),
    }


def compare_primary(audit, p, live):
    meta = json.loads((FOLDER / "analysis.json").read_bytes())
    check(meta["rng"] == 261303 and meta["resamples"] == 20000, "primary resampling")
    audit.compare("percentile limits", [1 / 160, 159 / 160], meta["limits"])
    point = np.array(p["per_seed"])
    rows = []
    for i, (name, bounds) in enumerate(zip(LABELS, p["intervals"], strict=True)):
        rows.append(
            {
                "contrast": name,
                "effect": p["mean"][i],
                "low": bounds["low"],
                "high": bounds["high"],
                "positive": int((point[:, i] > 0).sum()),
                "negative": int((point[:, i] < 0).sum()),
            }
        )
    with np.load(FOLDER / "bootstrap.npz", allow_pickle=False) as z:
        audit.compare("contrast labels", LABELS, z["labels"])
        audit.compare("per-seed contrasts", point, z["per_seed"], TOL, group="contrasts")
        audit.compare("per-seed signs", np.sign(point), np.sign(z["per_seed"]))
        audit.compare("primary draws", live["refitted"], z["contrasts"], TOL, group="primary_draws")
        for column, key in (("low", "lower"), ("high", "upper")):
            audit.compare(key, [r[column] for r in rows], z[key], TOL, group="contrasts")
        audit.compare(
            "directions",
            [r["direction"] for r in p["intervals"]],
            [direction(a, b) for a, b in zip(z["lower"], z["upper"], strict=True)],
        )
    return compare_table(audit, "contrasts", rows, "contrast")


def compare_secondary(audit, s, adjusted):
    check(tuple(s["policies"]) == POLICIES[:3], "secondary acquisitions")
    rows = []
    for r in s["by_seed"]:
        for i, name in enumerate(s["policies"]):
            a, b = r["scales"][i]
            x, y = r["brier"][i]
            rows.append(
                {
                    "policy": name,
                    "seed": str(r["seed"]),
                    "original": a,
                    "adjusted": b,
                    "original_brier": x,
                    "adjusted_brier": y,
                }
            )
    first = [r["grid_indices"] for r in s["by_seed"]]
    choices = np.concatenate(([first], adjusted["choices"]), axis=0).swapaxes(1, 2)
    dropped = np.array([r["point_dropped"] for r in s["by_seed"]]).sum(axis=(1, 2))
    total = dropped + adjusted["dropped"].sum(axis=(0, 2, 3))
    point = [*s["gaps"], s["change"]]
    repeats = np.column_stack([adjusted["gaps"], adjusted["change"]])
    with np.load(FOLDER / "standardized.npz", allow_pickle=False) as z:
        audit.compare("class counts", adjusted["counts"], z["counts"])
        audit.compare("excluded categories", total, z["dropped"])
        audit.compare("unadjusted fits", choices[..., 0], z["unadjusted"])
        audit.compare("standardized fits", choices[..., 1], z["choices"])
        audit.compare(
            "gap point and draws",
            np.vstack([point, repeats]),
            z["gaps"],
            TOL,
            group="secondary_gaps",
        )
    meta = json.loads((FOLDER / "standardized.json").read_bytes())
    check(
        meta["draws"] == 20000
        and meta["original_missing"] == dropped.sum()
        and meta["missing_including_refits"] == total.sum(),
        "secondary support",
    )
    audit.compare(
        "gap estimates",
        point,
        [meta[k] for k in ("before", "after", "change")],
        TOL,
        group="secondary_gaps",
    )
    audit.compare("95% endpoints", s["interval"], meta["interval"], TOL, group="secondary_gaps")
    check(direction(*s["interval"]) == direction(*meta["interval"]), "secondary direction")
    return compare_table(audit, "scales", rows, "policy", "seed")


def compare(primary, secondary):
    audit = Audit()
    p, s, live, adjusted, code, inputs = validate_replays(audit, primary, secondary)
    sizes = {}
    sizes["contrasts"] = compare_primary(audit, p, live)
    sizes["scales"] = compare_secondary(audit, s, adjusted)
    temperatures, nll, boundaries = compare_fits(audit, p, live)
    sizes.update(compare_metrics(audit, primary, s, temperatures))
    fixed = s["metrics"]["fixed_2"][-1]
    return {
        "status": "pass",
        "python": p["python"],
        "numpy": p["numpy"],
        "sha256": {
            "frozen_python": code,
            "replay_inputs": inputs,
            "standardized.json": digest(FOLDER / "standardized.json"),
        },
        "table_rows": sizes,
        "fitted_scales": len(p["fits"]),
        "fits_at_grid_boundary": boundaries,
        "per_system_losses": nll,
        "primary_contrast_values": live["refitted"].size,
        "class_counts": adjusted["counts"].size,
        "secondary_grid_choices_including_point": adjusted["choices"].size
        + adjusted["choices"][0].size,
        "secondary_gap_values_including_point": 3 * (len(adjusted["change"]) + 1),
        "maximum_absolute_error": audit.maxima,
        "primary": {
            key: [p["mean"][i], r["low"], r["high"]]
            for i, (key, r) in enumerate(zip(LABELS, p["intervals"], strict=True))
        },
        "secondary": {
            "smol_random_entropy_brier": [x[1] for x in s["brier"]],
            "gaps": s["gaps"],
            "change": [s["change"], *s["interval"]],
        },
        "fixed_two": {
            "brier": fixed["brier"],
            "trials": fixed["n"],
            "confident": fixed["counts"]["confident"],
            "confident_errors": fixed["counts"]["confident_errors"],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare(args.primary, args.secondary), sort_keys=True, indent=2, allow_nan=False)
    )
