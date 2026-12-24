"""Check exact census weights and paired directions without ML dependencies.

For a separate optimizer and deployment replay use tools.confirmcheck.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "results/confirmation"
PROTOCOL = "498d68f12d73dd2755ab3c3e25791a142f78df89aab5be53dd3fe0375103e91e"
MODES = ("together", "paired", "rotated")
WEIGHTS = {12: 5760, 14: 25344, 18: 105216, 20: 58752}
SEEDS = tuple(range(17001, 17065))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def near(expected, actual):
    return isclose(float(expected), float(actual), rel_tol=0, abs_tol=2e-15)


def records(folder, stem):
    with (folder / "tables" / (stem + ".csv")).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def training(folder):
    rows = records(folder, "training")
    by_seed = defaultdict(dict)
    measured = {m: 0 for m in MODES}
    for r in rows:
        mode, seed = r["method"], int(r["seed"])
        require(seed in SEEDS and mode in MODES and mode not in by_seed[seed], "roster")
        require(
            (int(r["steps"]), int(r["episodes"]), int(r["padded"])) == (384, 36864, 110592),
            "wrong update budget",
        )
        require(0 < int(r["measured"]) <= 110592, "bad test count")
        measured[mode] += int(r["measured"])
        by_seed[seed][mode] = r["exposure"]
    require(len(rows) == 192, "fit count")
    require(len({r["exposure"] for r in rows}) == len(SEEDS), "reused schedule")
    for seed in SEEDS:
        require(len(set(by_seed[seed].values())) == 1, "different schedule within seed")
    return measured


def direct(rows):
    scores = {}
    for row in rows:
        if row["policy"] not in MODES:
            continue
        key = (int(row["seed"]), row["policy"], row["rows"])
        require(key not in scores, "duplicate score")
        f = Fraction(row["success_fraction"])
        require(0 <= f <= 1 and near(f, row["success"]), "wrong success fraction")
        scores[key] = f
    sizes = [str(n) for n in WEIGHTS] + ["16", "heldout"]
    require(set(scores) == {(s, m, n) for s in SEEDS for m in MODES for n in sizes}, "score roster")
    values = {}
    for seed in SEEDS:
        for mode in MODES:
            total = sum(w * scores[seed, mode, str(n)] for n, w in WEIGHTS.items())
            v = values[seed, mode] = total / 195072
            require(v == scores[seed, mode, "heldout"], "wrong held-out census weighting")
    return values


def run(folder):
    actual = sha256((ROOT / "experiments/confirmation/PROTOCOL.md").read_bytes()).hexdigest()
    require(actual == PROTOCOL, "unexpected protocol")
    decision = json.loads((folder / "tables/decision.json").read_text())
    require(
        tuple(decision["seeds"]) == SEEDS and decision["bootstrap"] == 147523
        and decision["resamples"] == 50000 and decision["protocol"] == PROTOCOL,
        "incorrect decision settings",
    )
    counts = training(folder)
    values = direct(records(folder, "per_seed"))
    policies = [r for r in records(folder, "policies") if r["rows"] == "heldout"]
    methods = {}
    for mode in MODES:
        [entry] = [r for r in policies if r["policy"] == mode]
        rate = mean(values[s, mode] for s in SEEDS)
        require(near(rate, entry["success"]) and int(entry["runs"]) == len(SEEDS), "rate")
        methods[mode] = dict(exact_mean=str(rate), percentage=float(100 * rate), tests=counts[mode])
    contrasts = records(folder, "contrasts")
    require([r["b"] for r in contrasts] == ["together", "rotated"], "wrong controls")
    results = {}
    for row in contrasts:
        m = row["b"]
        diff = [values[s, "paired"] - values[s, m] for s in SEEDS]
        directions = [sum(d > 0 for d in diff), diff.count(0), sum(d < 0 for d in diff)]
        require(
            row["rows"] == "heldout" and row["metric"] == "success" and row["a"] == "paired"
            and float(row["level"]) == 0.975,
            "wrong endpoint",
        )
        require(
            directions == [int(row[k]) for k in ("positive", "equal", "negative")],
            "seed signs",
        )
        require(near(mean(diff), row["difference"]) and near(median(diff), row["median"]), "shift")
        require(all(
            near(x, y) for x, y in zip(diff, row["by_seed"].split(), strict=True)
        ), "seed order")
        require(-1 <= float(row["lo"]) <= float(row["hi"]) <= 1, "invalid interval")
        omit = [(sum(diff) - d) / (len(diff) - 1) for d in diff]
        results[m] = dict(
            exact_mean=str(mean(diff)), exact_median=str(median(diff)), signs=directions,
            percentage_points=float(100 * mean(diff)),
            leave_one_seed_out_range_pp=[float(100 * f(omit)) for f in (min, max)],
        )
    positive = [float(r["lo"]) > 0 for r in contrasts]
    require(decision["decisions"] == {
        "positive_vs_conventional": positive[0], "positive_vs_both_controls": all(positive),
    }, "unexpected decision")
    return dict(heldout=sum(WEIGHTS.values()), methods=methods, paired_minus=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FULL)
    parser.add_argument("--print", action="store_true", help="display without comparing the receipt")
    args = parser.parse_args()
    output = json.dumps(run(args.folder), indent=2, sort_keys=True) + "\n"
    if not args.print:
        expected = ROOT / "results/audit/confirmation-exact.json"
        require(output == expected.read_text(encoding="utf8"), "unexpected exact results")
    print(output, end="")
