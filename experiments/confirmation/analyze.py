"""Fixed endpoints for the fresh-seed study. Never pool with the first 12 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import census
from experiments.merge import load
from experiments.strict.analyze import HELD
from experiments.strict.data import digest, plan, require
from experiments.strict.evaluate import CENSUS

from .train import HERE, MODES, PROTOCOL, SEEDS, SMOKE

RESAMPLES = 50_000
BOOTSTRAP = 147523
CONTROLS = ("together", "rotated")


def dataset(folder, n, seeds):
    with np.load(CENSUS / f"rows{n}.npz", allow_pickle=False) as src:
        graph = {k: src[k] for k in ("features", "q", "weights")}
    saved = load(folder / "deploy" / f"rows{n}.npz")
    roster = ["entropy", "last", *(f"{m}:{s}" for s in seeds for m in MODES)]
    require(saved["names"].tolist() == roster, "roster changed")
    actual = saved["events"]
    require(
        actual.shape == (len(roster), len(graph["q"]), 120, 4) and actual.dtype == np.uint8,
        "wrong event dimensions",
    )
    require(int(graph["weights"].sum()) == census.COUNT[n], "wrong population")
    graph.update(events=actual, names=roster)
    return graph


def tables(folder, seeds):
    heldout = census.summaries({n: dataset(folder, n, seeds) for n in HELD})
    train = census.summaries({16: dataset(folder, 16, seeds)})
    for name, rows in heldout.items():
        for r in rows:
            if r["rows"] == "all":
                r["rows"] = "heldout"
        rows.extend(r for r in train[name] if r["rows"] == "16")
    require(heldout["information"][0]["ordered_pairs"] == 195072, "wrong held-out mass")
    return heldout


def contrasts(detail, seeds=SEEDS):
    rows = [r for r in detail if r["rows"] == "heldout" and r["policy"] in MODES]
    values = {(int(r["seed"]), r["policy"]): float(r["success"]) for r in rows}
    require(
        len(rows) == len(values) == len(seeds) * 3
        and set(values) == {(s, m) for s in seeds for m in MODES},
        "missing or repeated condition",
    )
    require(all(0 <= x <= 1 for x in values.values()), "invalid certification rate")
    draws = np.random.default_rng(BOOTSTRAP).integers(len(seeds), size=(RESAMPLES, len(seeds)))
    comparisons = []
    for control in CONTROLS:
        delta = np.asarray([values[s, "paired"] - values[s, control] for s in seeds])
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.0125, 0.9875], method="linear")
        comparisons.append(
            dict(
                rows="heldout",
                metric="success",
                a="paired",
                b=control,
                level=0.975,
                difference=float(delta.mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delta)),
                positive=int((delta > 0).sum()),
                equal=int((delta == 0).sum()),
                negative=int((delta < 0).sum()),
                by_seed=" ".join(map(str, delta.tolist())),
            )
        )
    return comparisons


def verdict(rows):
    require(len(rows) == 2 and tuple(r["b"] for r in rows) == CONTROLS, "unexpected contrasts")
    recover = bool(rows[0]["lo"] > 0)
    return {
        "positive_vs_conventional": recover,
        "positive_vs_both_controls": recover and bool(rows[1]["lo"] > 0),
    }


def run(folder, check=False, smoke=False):
    plan()
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed confirmation protocol")
    seeds = SMOKE if smoke else SEEDS
    results = tables(folder, seeds)
    results["contrasts"] = contrasts(results["per_seed"], seeds)
    folder = folder / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in results.items():
        path = folder / (key + ".csv")
        require(not check or path.is_file(), "missing table")
        census.write_table(rows, path)
        print(key, len(rows), flush=True)
    report = dict(
        protocol=PROTOCOL,
        seeds=list(seeds),
        resamples=RESAMPLES,
        bootstrap=BOOTSTRAP,
        decisions=None if smoke else verdict(results["contrasts"]),
    )
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    path = folder / "decision.json"
    if check or path.exists():
        require(path.read_text() == text, "different decision")
    else:
        with path.open("x") as f:
            f.write(text)
    if not smoke:
        print(report["decisions"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check, a.smoke)
