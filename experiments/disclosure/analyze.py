"""Exact per-pair means and prespecified pointwise whole-system intervals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as F
from gzip import open as gzopen
import json
from pathlib import Path

from .evaluate import CENSUS, COUNTS, FILES, PLAN, VIEWS, canonical, digest, plan, require

STEPS = tuple(zip(VIEWS, VIEWS[1:]))
WEIGHTS = {"five": 356352, "six": 1520640}
STUDY = "optics", 3


def summarize_path(row, view):
    """Recover terminal totals from both hidden settings and every target."""
    score = row["scores"][view]
    n, m, h = (row[k] for k in ("n", "m", "budget"))
    require(len(score["paths"]) == 2, "missing setting")
    wins = tests = unique = 0
    for arm in score["paths"]:
        require(len(arm) == n, "missing targets")
        for name, (indices, live, success) in enumerate(arm):
            require(type(live) is int and live < 1 << n and live > 0 and live >> name & 1,
                    "lost truth or invalid survivor mask")
            require(type(success) is int and success in (0, 1)
                    and (success or live.bit_count() > 1), "inconsistent outcome")
            require(len(set(indices)) == len(indices) <= h
                    and all(type(x) is int and 0 <= x < m for x in indices), "invalid trace")
            wins += success
            unique += int(live.bit_count() == 1)
            tests += len(indices)
    require((wins, unique, tests) == (score["won"], score["unique"], score["tests"]),
            "summary differs from paths")
    return dict(success=F(wins, 2*n), unique=F(unique, 2*n), ambiguity=F(wins-unique, 2*n),
                cost=F(tests, 2*n))


def read(folder, key):
    """Read the exact planned reports, checking pairing, headers and costs."""
    file = folder / "paths" / f"{key}.jsonl.gz"
    budgets = (3,) if key in CENSUS else (3, 4)
    groups = {h: [] for h in budgets}
    with gzopen(file, "rt", encoding="utf8") as stream:
        require(json.loads(next(stream)) == dict(source=digest(FILES[key]), protocol=PLAN, cohort=key),
                "catalog or protocol changed", key)
        seen = set()
        for i in range(COUNTS[key]):
            base = None
            for budget in budgets:
                row = json.loads(next(stream))
                require(row["budget"] == budget and set(row["scores"]) == set(VIEWS), "protocol")
                label = row["menu"]
                w = row["weight"]
                require(type(w) is int and w >= 1, "invalid weight")
                if key in CENSUS:
                    require(label == f"{key}-{i}", "census order")
                else:
                    require(w == 1, "catalog system has nonunit weight")
                pair = tuple(row[k] for k in ("menu", "n", "m", "weight", "largest_class"))
                require((base is None or pair == base) and label not in seen, "menu pairing")
                base = pair
                scores = {v: summarize_path(row, v) for v in VIEWS}
                for a, b in STEPS:
                    s, t = scores[a], scores[b]
                    require((t["success"], -t["cost"]) >= (s["success"], -s["cost"]),
                            "information order", label)
                if budget == 3:
                    largest = row["largest_class"]
                    x = scores["mask"]["success"] - scores["raw"]["success"]
                    y = scores["counts"]["success"] - scores["mask"]["success"]
                    require(largest*x + (largest+3)*y <= F(largest, 2), "mask tradeoff", label)
                groups[budget].append((w, scores))
            seen.add(base[0])
        require(next(stream, None) is None, "extra report", key)
    return digest(file), groups


def contrasts(group):
    """One row of exact rates per system. Ordered frequencies are applied later."""
    for w, scores in group:
        changes = {}
        for a, b in STEPS:
            gain = scores[b]["success"] - scores[a]["success"]
            saving = scores[a]["cost"] - scores[b]["cost"]
            changes[b + "-" + a] = dict(rate=gain, improved=int(gain > 0),
                                        cost_only=int(not gain and saving > 0))
        yield w, changes


def means(entries, population):
    mass = 0
    totals = defaultdict(lambda: defaultdict(F))
    for w, record in entries:
        mass += w
        for k, fields in record.items():
            for name, value in fields.items():
                totals[k][name] += w*value
    require(mass == population, "wrong population")
    return {k: {f: str(v / mass) for f, v in d.items()} for k, d in totals.items()}


def intervals(group):
    import numpy as np

    require(len(group) == 320 and all(w == 1 for w, _ in group), "primary systems")
    rows = list(contrasts(group))
    ids = np.random.default_rng(141120).integers(0, 320, (20000, 320))
    result = {}
    for key in rows[0][1]:
        result[key] = {}
        for name in ("rate", "improved"):
            values = np.array([float(s[key][name]) for _, s in rows])
            population = values[ids].mean(axis=1)
            bounds = np.quantile(population, [0.025, 0.975], method="linear")
            result[key][name] = [round(float(v), 12) for v in bounds]
    return result


def analyze(folder):
    plan()
    report = dict(protocol=PLAN, paths={}, populations=[])
    for key, n in COUNTS.items():
        mass = WEIGHTS.get(key, n)
        report["paths"][key], groups = read(folder, key)
        for budget, group in groups.items():
            item = dict(cohort=key, budget=budget, records=n, population=mass,
                        values=means(group, mass), differences=means(contrasts(group), mass))
            if (key, budget) == STUDY:
                item["pointwise_95"] = intervals(group)
            report["populations"].append(item)
    return report


def table(report):
    """A short human-readable view. Rates and increments are percentages."""
    headings = ["cohort", "budget", "records", "population"]
    headings += ["pct_"+v for v in VIEWS] + ["mean_tests_"+v for v in VIEWS]
    for a, b in STEPS:
        headings += [f"points_{b}_{a}", f"pct_improved_{b}_{a}"]
    yield "\t".join(headings)
    for item in report["populations"]:
        line = [str(item[name]) for name in headings[:4]]
        for name, scale in (("success", 100), ("cost", 1)):
            line += [f"{float(scale*F(item['values'][v][name])):.5f}" for v in VIEWS]
        for a, b in STEPS:
            changes = item["differences"][b+"-"+a]
            line += [f"{float(100*F(changes[tag])):.5f}" for tag in ("rate", "improved")]
        yield "\t".join(line)


def run(folder, check=False):
    report = analyze(folder)
    out = "\n".join(table(report)) + "\n"
    for name, content in (("summary.json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
                          ("summary.tsv", out)):
        path = folder / name
        if not check and not path.exists():
            with path.open("x", encoding="utf8", newline="\n") as f:
                f.write(content)
        require(path.read_bytes() == content.encode(), "analysis mismatch", name)
    print(out, end="")
    print("optics/3 pointwise", canonical(report["populations"][0]["pointwise_95"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.check)
