"""Compare actual acquisition with all tie choices of a greedy entropy baseline."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from functools import cache
from math import ceil
from pathlib import Path

import numpy as np

from probefork import Table

from .certify import counterexample
from .signals import csv_text
from .study import (
    ARMS,
    BUDGETS,
    EVALUATE,
    ROOT,
    SEEDS,
    archive,
    arrays,
    emit,
    panels,
    require,
)
from .tables import bounds


def envelope(t):
    """Return a solver for worst, first-index and best entropy tie choices."""

    @cache
    def value(s, b):
        columns = [s & x for x in t.columns]
        scores = [min(k.bit_count(), (s ^ k).bit_count()) for k in columns]
        highest = max(scores)
        if not highest:
            return (s.bit_count(),) * 3
        if not b:
            return (0,) * 3
        choices = []
        for x, score in zip(columns, scores, strict=True):
            if score == highest:
                choices.append(
                    tuple(
                        lo + hi
                        for lo, hi in zip(
                            value(x, b - 1), value(s ^ x, b - 1), strict=True
                        )
                    )
                )
        return min(v[0] for v in choices), choices[0][1], max(v[2] for v in choices)

    return value


def certificate(saved):
    """A sufficient, conservative row-count bound for all 1–4 test histories."""
    weights = saved["params"]
    maxima = []
    for remaining, gains in enumerate(weights["scales"], 1):
        if sum(map(Fraction, gains)) <= 0:
            return 0
        if remaining == 4:
            continue
        for gain, head in zip(gains, saved["heads"], strict=True):
            if gain < 0:
                return 0
            if gain > 0:
                maxima.extend(map(Fraction, head[1 : 5 - remaining]))
    # Every open state has >=2 survivors and all other rows have d>=1.
    # (n-2) * max(exp(d theta)) < 1 iff n <= ceil(1/max)-1 + 2.
    return ceil(1 / max(maxima)) + 1


def references(cohort, n, cols):
    shape = (len(cols), 2, 2)
    ref = {
        key: np.zeros(shape, np.int16)
        for key in ("worst", "entropy", "best", "rollout", "oracle")
    }
    for i, pair in enumerate(cols):
        for a, raw in enumerate(pair):
            table = Table(n, tuple(map(int, raw)))
            run = envelope(table)
            for b, h in enumerate(BUDGETS):
                for label, score in zip(
                    ("worst", "entropy", "best"), run(table.full, h), strict=True
                ):
                    ref[label][i, a, b] = score
    for a, arm in enumerate(ARMS):
        for b, h in enumerate(BUDGETS):
            path = ROOT / "results/paths" / f"{cohort}-{h}-{arm}.npz"
            with np.load(path, allow_pickle=False) as file:
                require(
                    np.array_equal(file["columns"], cols[:, a]),
                    "wrong reference tables",
                )
                labels = list(file["names"])
                live = file["live"]
                solved = live == file["cell"][None]
                ref["rollout"][:, a, b] = solved[labels.index("rollout")].sum(-1)
                ref["oracle"][:, a, b] = file["q"][:, 0]
                require(
                    np.array_equal(
                        ref["entropy"][:, a, b], solved[labels.index("entropy")].sum(-1)
                    )
                    and np.array_equal(
                        ref["oracle"][:, a, b], solved[labels.index("oracle")].sum(-1)
                    ),
                    "fixed reference disagreement",
                )
    require(
        np.all(ref["worst"] <= ref["entropy"])
        and np.all(ref["entropy"] <= ref["best"])
        and np.all(ref["best"] <= ref["oracle"]),
        "inconsistent greedy envelope",
    )
    return ref


def trace(raw, n, cols):
    """Label every purchase according to the actual history before buying it."""
    shape = (len(cols), 2, 2, n)
    require(
        tuple(raw["names"]) == ("basis",) and raw["reward"].shape == (1, *shape),
        "wrong records",
    )
    purchase = raw["purchase"][0]
    available = np.zeros(shape, dtype=bool)
    counts = {
        key: np.zeros(shape, dtype=np.int16)
        for key in ("queries", "open", "inferior", "redundant", "other_best")
    }
    full = np.uint32((1 << n) - 1)
    hidden = np.arange(n, dtype=np.uint32)
    cells = np.full((len(cols), 2, n), full, np.uint32)
    for column in cols.transpose(2, 0, 1):
        c = column[:, :, None]
        cells &= np.where((c >> hidden) & 1, c, full ^ c)
    for b, h in enumerate(BUDGETS):
        active = np.full_like(cells, full)
        used = np.zeros_like(cells)
        for step in range(h):
            entry = purchase[:, :, b, :, step]
            test, answer = entry & 127, entry >> 7
            bit = np.uint32(1) << test.astype(np.uint32)
            require(not np.any(used & bit), "repeated measurement")
            used |= bit
            yes = np.bitwise_count(active[..., None] & cols[:, :, None, :])
            minority = np.minimum(yes, np.bitwise_count(active)[..., None] - yes)
            chosen = np.take_along_axis(minority, test[..., None], axis=3)[..., 0]
            best = minority.max(axis=3)
            open_record = best > 0
            require(
                np.array_equal(open_record, active != cells), "incorrect open state"
            )
            counts["queries"][:, :, b] += 1
            counts["open"][:, :, b] += open_record
            counts["inferior"][:, :, b] += chosen < best
            counts["redundant"][:, :, b] += (chosen == 0) & open_record
            counts["other_best"][:, :, b] += (
                open_record & (chosen == best) & (test != minority.argmax(3))
            )
            column = np.take_along_axis(cols, test, axis=2)
            require(
                np.array_equal((column >> hidden) & 1, answer), "fabricated observation"
            )
            active &= np.where(answer, column, full ^ column)
        available[:, :, b] = active == cells
    counts["available"] = available
    counts["certified"] = raw["reward"][0] == 1
    return {key: values.sum(-1, dtype=np.int16) for key, values in counts.items()}


def analyze(folder, name, models):
    n, cols = panels(name)
    ref = references(name, n, cols)
    records = []
    for seed, model in zip(SEEDS, models, strict=True):
        data = arrays(folder / "basis/evaluation" / f"{name}-{seed}.npz")
        require(int(data["seed"]) == seed, "wrong seed")
        observed = trace(data, n, cols)
        achieved = observed["available"]
        above = achieved > ref["best"]
        below = achieved < ref["worst"]
        require(
            np.all(achieved <= ref["oracle"])
            and np.all((~(above | below)) | (observed["inferior"] > 0)),
            "impossible greedy deviation",
        )
        if certificate(model) >= n:
            require(
                not np.any(observed["inferior"]), "failure of analytic entropy bound"
            )
        if counterexample(model["params"])[0] == "none":
            require(
                np.array_equal(achieved, observed["certified"]),
                "incorrect universal reporter",
            )
        records.append(observed)
    actions = {key: np.stack([record[key] for record in records]) for key in records[0]}
    archive(
        folder / "greedy" / f"{name}.npz",
        seeds=np.array(SEEDS),
        budgets=np.array(BUDGETS),
        columns=cols,
        **ref,
        **actions,
    )
    actual = actions["available"]
    effects = dict(
        available=actual / n,
        above_entropy_envelope=actual > ref["best"],
        below_entropy_envelope=actual < ref["worst"],
        only_entropy_decisions=actions["inferior"] == 0,
        **{f"basis_minus_{key}": (actual - values) / n for key, values in ref.items()},
    )
    estimates = []
    for key, values in effects.items():
        per_panel = values.astype(float).mean((2, 3))
        lo, hi = bounds(per_panel)
        estimates.append(
            dict(
                cohort=name, metric=key, estimate=float(per_panel.mean()), lo=lo, hi=hi
            )
        )
    summaries = []
    for index, seed in enumerate((*SEEDS, "all")):
        per_run = {k: v if seed == "all" else v[index] for k, v in actions.items()}
        queried, opened = (int(per_run[k].sum()) for k in ("queries", "open"))
        row = dict(
            cohort=name,
            seed=seed,
            n=n,
            count_bound=certificate(models[index]) if seed != "all" else "",
            panels=per_run["available"].size,
            purchases=queried,
            open_purchases=opened,
            strict_departures_fraction=per_run["inferior"].sum() / opened,
            other_tied_fraction=per_run["other_best"].sum() / opened,
            redundant_when_open=per_run["redundant"].sum() / opened,
            after_resolution=(queried - opened) / queried,
            **{k: float(v.mean() / n) for k, v in ref.items()},
            **{
                k: float(v.mean() if seed == "all" else v[index].mean())
                for k, v in effects.items()
            },
        )
        summaries.append(row)
    print(name, summaries[-1], flush=True)
    return summaries, estimates


def run(folder):
    models = [
        json.loads((folder / f"basis/deploy/{s}.json").read_text())["basis"]
        for s in SEEDS
    ]
    rates = []
    intervals = []
    for cohort in EVALUATE:
        report, comparisons = analyze(folder, cohort, models)
        rates.extend(report)
        intervals.extend(comparisons)
    emit(folder / "greedy/rates.csv", csv_text(rates))
    emit(folder / "greedy/estimates.csv", csv_text(intervals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
