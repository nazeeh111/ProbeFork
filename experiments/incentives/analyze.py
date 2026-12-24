"""Compute the planned paired contrasts from authoritative terminal records."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tools.joint.signals import csv_text
from tools.joint.study import SEEDS, arrays, emit, require
from tools.joint.tables import check_trace, resamples

from .data import READERS, SPEC, load, plan
from .evaluate import METHODS

CONTRASTS = (
    ("priority", "signed"),
    ("priority", "peer"),
    ("paired", "priority"),
    ("priority", "evidence"),
)
FOCAL = ("available", "certified")
EXTRAS = ("unsupported", "reward", "valid", "identified", "ambiguous", "exact_set")


def interval(d, coverage):
    """Cartesian seed-by-system means, retaining every matched outcome."""
    n, p = d.shape
    a, b = resamples(n, p)
    z = np.einsum("ij,ij->i", a @ d, b) / d.size
    tail = (1 - coverage) / 2
    return np.quantile(z, [tail, 1 - tail]).tolist()


def references(folder, name, n, size):
    f = folder / "reference" / f"{name}.csv"
    with f.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    key = [(int(r["system"]), r["arm"], int(r["budget"]), int(r["n"])) for r in rows]
    require(
        key == [(i, a, h, n) for i in range(size) for a in ("left", "right") for h in (3, 4)],
        "classical roster",
    )
    return {
        m: np.asarray([int(r[m]) for r in rows]).reshape(size, 2, 2)
        for m in ("fixed", "entropy", "exact")
    }


def summarize(folder, name, seed_list=SEEDS):
    n, systems = load(folder, name)
    size = len(systems)
    denom = size * 4 * n
    classical = references(folder, name, n, size)
    by_seed = []
    all_metrics = {}
    for seed in seed_list:
        p = folder / "evaluation" / f"{name}-{seed}.npz"
        raw = arrays(p)
        result = check_trace(raw, systems, n, seed, methods=METHODS)
        require(
            np.all(result["available"].sum(-1) <= classical["exact"]), "above theoretical ceiling"
        )
        require(np.all(result["certified"] <= result["available"]), "invalid success")
        for k, x in result.items():
            all_metrics.setdefault(k, []).append(x.mean(axis=(2, 3, 4)))
        for j, mode in enumerate(METHODS):
            by_seed.append(
                dict(
                    cohort=name,
                    mode=mode,
                    seed=seed,
                    trials=denom,
                    **{k: int(x[j].sum()) for k, x in result.items()},
                )
            )
    values = {k: np.stack(rows) for k, rows in all_metrics.items()}
    rates = []
    total = denom * len(seed_list)
    for j, mode in enumerate(METHODS):
        rates.append(
            dict(
                cohort=name,
                mode=mode,
                trials=total,
                **{k: v[:, j].mean() for k, v in values.items()},
            )
        )

    def focus(key, scope, method):
        # Keep the seed-by-system layout. The two coordinate systems
        # are averaged within a cell before any resampling.
        ids = [
            METHODS.index(f"{tag}-{method}")
            for tag in (READERS if scope == "average" else (scope,))
        ]
        return values[key][:, ids].mean(axis=1)

    contrasts = []
    for scope in ("average", *READERS):
        for x, y in CONTRASTS:
            for key in (*FOCAL, *EXTRAS):
                first, second = focus(key, scope, x), focus(key, scope, y)
                diff = first - second
                main = (
                    name == "fresh"
                    and scope == "average"
                    and (x, y) == CONTRASTS[0]
                    and key in FOCAL
                )
                confidence = 0.975 if main else 0.95
                lo, hi = interval(diff, confidence)
                contrasts.append(
                    dict(
                        cohort=name,
                        reader=scope,
                        x=x,
                        y=y,
                        metric=key,
                        primary=int(main),
                        x_rate=first.mean(),
                        y_rate=second.mean(),
                        diff=diff.mean(),
                        level=confidence,
                        lo=lo,
                        hi=hi,
                        seed_differences=" ".join(str(z) for z in diff.mean(1)),
                    )
                )
    oracle = dict(cohort=name, trials=denom, **{k: v.sum() / denom for k, v in classical.items()})
    return dict(rates=rates, contrasts=contrasts, seedwise=by_seed, reference=[oracle])


def run(folder, check=False):
    plan()
    merged = {}
    for name in SPEC:
        out = summarize(folder, name)
        for key, entries in out.items():
            merged.setdefault(key, []).extend(entries)
    for key, entries in merged.items():
        target = folder / "tables" / f"{key}.csv"
        data = csv_text(entries)
        if check:
            require(target.read_text(encoding="utf-8") == data, f"changed estimates {key}")
        else:
            emit(target, data)
    focus = [r for r in merged["contrasts"] if r["primary"]]
    require(len(focus) == 2, "focal roster")
    for r in focus:
        print(r["metric"], r["diff"], r["lo"], r["hi"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    run(opts.folder, opts.check)
