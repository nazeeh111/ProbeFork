"""Population-weighted comparisons with bootstrap variation over optimization seeds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import census, native
from experiments.merge import load
from probefork import Table, joint_histogram

from .data import HOME, MODES, SEEDS, plan, population, require

CENSUS = HOME / "results/census"
HELD = (12, 14, 18, 20)
TARGETS = (("together", "replaced"), ("together", "apart"), ("paired", "together"))
SECONDARY = (
    ("paired", "restricted"),
    ("paired", "replaced"),
    ("paired", "initial"),
    ("together", "initial"),
    ("step_together", "together"),
    ("step_paired", "paired"),
    ("step_paired", "step_together"),
    ("step_paired", "step_last"),
)
LEVEL = 1 - 0.05 / 3


def profiles(t):
    words = [sum(v << j for j, v in enumerate(row)) for row in t.rows()]
    return tuple(sorted(Counter(v & bits for v in words).values()) for bits in range(32))


def diagnose(data):
    """Quantify the matches preserved by chance in the control population."""
    mass = data["weights"]
    summary = {}
    for kind in ("strict", "replaced"):
        pairs = data[kind]
        q = native.oracle(16, pairs.reshape(-1, 5), 3)[0][:, 1:].reshape(len(pairs), 2, 5)
        counts = Counter()
        totals = Counter()
        for ix, (cols, w) in enumerate(zip(pairs, mass, strict=True)):
            a, b = (Table(16, tuple(map(int, x))) for x in cols)
            old = Table(16, a.columns[:4])
            require(np.array_equal(cols[:, :4], data["strict"][ix, :, :4]), "old tests differ")
            require(
                a.columns[:4] == b.columns[:4] and a.columns[-1] != b.columns[-1],
                "bad intervention",
            )
            require(len(a.blocks) == len(b.blocks) == 16 and len(old.blocks) < 16, "old ties")
            for d, t in enumerate((a, b)):
                orig = int(data["strict"][ix, d, -1])
                new = t.columns[-1]
                require(
                    orig.bit_count() == new.bit_count()
                    and all(v.bit_count() == 1 or v & orig == v & new for v in old.blocks),
                    "control changed",
                )
            x, y = q[ix]
            flags = dict(
                total=True,
                labeled_pairs=joint_histogram(a) == joint_histogram(b),
                all_profiles=profiles(a) == profiles(b),
                disjoint=not np.any((x == x.max()) & (y == y.max())),
                original_set=set(cols[:, -1]) == set(data["strict"][ix, :, -1]),
            )
            flags["all_three"] = all(
                flags[k] for k in ("labeled_pairs", "all_profiles", "disjoint")
            )
            counts.update(k for k, s in flags.items() if s)
            totals.update({k: int(w) if s else 0 for k, s in flags.items()})
        summary[kind] = {
            "records": {k: counts[k] for k in sorted(totals)},
            "weighted": dict(totals),
        }
    require(summary["strict"]["weighted"]["all_three"] == 161280, "wrong training assumptions")
    return summary


def label(x):
    return x.replace("smol_summary", "restricted")


def dataset(folder, n):
    with np.load(CENSUS / f"rows{n}.npz", allow_pickle=False) as src:
        graph = {k: src[k] for k in ("features", "q", "weights")}
    saved = load(folder / "deploy" / f"rows{n}.npz")
    roster = ["entropy", "last", *(f"{m}:{s}" for s in SEEDS for m in ("initial", *MODES))]
    require(saved["names"].tolist() == roster, "roster changed")
    require(saved["events"].shape == (len(roster), len(graph["q"]), 120, 4), "event archive shape")
    require(saved["events"].dtype == np.uint8, "event type")
    require(int(graph["weights"].sum()) == census.COUNT[n], "wrong total mass")
    graph.update(
        events=saved["events"], names=[s.replace("restricted:", "smol_summary:") for s in roster]
    )
    return graph


def tables(folder):
    test = {n: dataset(folder, n) for n in HELD}
    hold = census.summaries(test)
    training = census.summaries({16: dataset(folder, 16)})
    for key, rows in hold.items():
        for row in rows:
            if row["rows"] == "all":
                row["rows"] = "heldout"
        rows.extend(r for r in training[key] if r["rows"] == "16")
        for row in rows:
            if "policy" in row:
                row["policy"] = label(row["policy"])
    require(hold["information"][0]["ordered_pairs"] == 195072, "wrong held-out weight")
    return hold


def comparisons(rows):
    rng = np.random.default_rng(88973)
    bootstrap = rng.integers(len(SEEDS), size=(20000, len(SEEDS)))
    group = {(r["rows"], r["policy"], str(r["seed"])): r for r in rows}
    require(len(group) == len(rows), "duplicate record")
    out = []
    for size in ("heldout", "16", *map(str, HELD)):
        for metric in ("success", "opening", "both", "switch"):

            def values(key):
                return np.array(
                    [
                        float(group[size, key, "" if key == "step_last" else str(seed)][metric])
                        for seed in SEEDS
                    ]
                )

            for a, b in TARGETS + SECONDARY:
                diff = values(a) - values(b)
                focus = size == "heldout" and metric == "success" and (a, b) in TARGETS
                confidence = LEVEL if focus else 0.95
                tail = (1 - confidence) / 2
                lo, hi = np.quantile(diff[bootstrap].mean(axis=1), [tail, 1 - tail])
                out.append(
                    dict(
                        rows=size,
                        metric=metric,
                        a=a,
                        b=b,
                        primary=int(focus),
                        level=confidence,
                        difference=float(diff.mean()),
                        lo=float(lo),
                        hi=float(hi),
                        positive=int((diff > 0).sum()),
                        equal=int((diff == 0).sum()),
                        by_seed=" ".join(map(str, diff.tolist())),
                    )
                )
    require(sum(row["primary"] for row in out) == 3, "wrong number of contrasts")
    return out


def run(folder, check=False):
    plan()
    dest = folder / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    populations = diagnose(population())
    target = dest / "population.json"
    encoded = json.dumps(populations, sort_keys=True, indent=2) + "\n"
    if check or target.exists():
        require(target.read_text() == encoded, "changed control statistics")
    else:
        with target.open("x") as f:
            f.write(encoded)
    print(encoded, flush=True)
    result = tables(folder)
    result["contrasts"] = comparisons(result["per_seed"])
    for key, rows in result.items():
        path = dest / (key + ".csv")
        require(not check or path.is_file(), "missing table")
        census.write_table(rows, path)
    for row in result["contrasts"]:
        if row["primary"]:
            print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.check)
