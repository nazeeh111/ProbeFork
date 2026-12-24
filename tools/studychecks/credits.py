"""Leave each optimization seed out and decompose joint certification by correspondence."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/correspondence/tables"
SEEDS = [str(i) for i in json.loads((ROOT / "experiments/run.json").read_text())["seeds"]]
CONTROLS = ("own", "shuffled", "averaged")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rates(row, n):
    """Reconstruct integer sums across the two budgets before forming effects."""
    out = {}
    for name, scale in (("both", 16), ("identified", 16), ("ambiguous", 16), ("independent", 256)):
        denominator = 2 * n * scale
        scaled = float(row[name]) * denominator
        require(abs(scaled - round(scaled)) < 1e-8, "non-integral aggregate")
        out[name] = Fraction(round(scaled), denominator)
    out["covariance"] = out["both"] - out["independent"]
    require(out["both"] == out["identified"] + out["ambiguous"], "wrong joint components")
    require(abs(float(out["covariance"]) - float(row["covariance"])) < 1e-12, "wrong covariance")
    return out


def audit():
    entries = defaultdict(dict)
    with (TABLES / "seedwise.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            label, _, s = row["method"].partition(":")
            if label not in ("aligned", *CONTROLS) or row["budget"] != "both":
                continue
            group = entries[row["cohort"], label]
            require(s not in group, "duplicate seed")
            n = {"aperture": 320, "signed": 128}[row["cohort"]]
            require(int(row["systems"]) == n, "wrong sample")
            group[s] = rates(row, n)
    require(len(entries) == 8 and len(SEEDS) == 12, "incomplete cohorts")
    require(all(list(x) == SEEDS for x in entries.values()), "wrong roster")
    with (TABLES / "contrasts.csv").open(encoding="utf8") as f:
        contrasts = {
            (row["cohort"], row["control"]): row
            for row in csv.DictReader(f)
            if row["metric"] == "both" and row["budget"] == "both"
        }
    result = {}
    for cohort in ("aperture", "signed"):
        out = result[cohort] = {}
        for method in CONTROLS:
            a, b = entries[cohort, "aligned"], entries[cohort, method]
            x = [a[s]["both"] - b[s]["both"] for s in SEEDS]
            k = len(x)
            avg = sum(x) / k
            ref = contrasts[cohort, method]
            require(abs(float(avg) - float(ref["diff"])) < 1e-12, "different mean")
            require(
                all(
                    abs(float(u) - float(v)) < 1e-12
                    for u, v in zip(x, ref["by_seed"].split(), strict=True)
                ),
                "different seed effects",
            )
            leave = [(sum(x) - v) / (k - 1) for v in x]
            decomposition = {
                key: sum(a[s][key] - b[s][key] for s in SEEDS) / k for key in a[SEEDS[0]]
            }
            require(
                avg == decomposition["independent"] + decomposition["covariance"],
                "incorrect decomposition",
            )
            out[method] = {
                "mean_fraction": str(avg),
                "mean": {key: float(y) for key, y in decomposition.items()},
                "positive": sum(v > 0 for v in x),
                "median": float(median(x)),
                "leave_one_out": dict(zip(SEEDS, map(float, leave), strict=True)),
                "range": [float(min(leave)), float(max(leave))],
            }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
