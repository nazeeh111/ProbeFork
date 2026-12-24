"""Replay published hold-out traces and repair just the final purchase.

Inputs are the released batched trajectories, not the retrospective feature
cache. All choices, earlier observations and stopping decisions stay fixed.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tools.check_census import POLICIES, RESULTS

from .model import ensure

PANELS = (
    ("circuit", 3),
    ("circuit", 4),
    ("optics", 3),
    ("optics", 4),
    ("stress-circuit", 3),
    ("stress-optics", 4),
)


def panel(path, digest, budget):
    import numpy as np

    ensure(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "unverified trace file")
    take = ("entropy", *POLICIES[2:])
    with np.load(path, allow_pickle=False) as source:
        its = source["names"].tolist()
        wanted = [its.index(label) for label in take]
        cols = source["columns"]
        traces = source["traces"][wanted]
        stored = source["live"][wanted]
        target = source["cell"]
    p, width = cols.shape
    ensure(traces.shape == (len(take), p, 16, budget), "unexpected trajectory shape")
    ensure((cols < 65536).all(), "outside 16-candidate population")
    atoms = np.arange(16, dtype=np.uint32)
    one = np.uint32(1) << atoms
    predicted = (cols[:, :, None] & one) > 0
    actual = (
        predicted.transpose(0, 2, 1).astype(np.uint32) << np.arange(width, dtype=np.uint32)
    ).sum(axis=-1, dtype=np.uint32)
    cell = ((actual[:, :, None] == actual[:, None, :]) * one).sum(-1, dtype=np.uint32)
    ensure(np.array_equal(cell, target), "wrong target partition")
    repeated = ((cell != one) * one).sum(-1, dtype=np.uint32)
    panel_index = np.arange(p)[None, :, None]

    def anchor(x):
        return np.bitwise_count((x & (0 - x)) - 1)

    live = np.full(traces.shape[:-1], 65535, dtype=np.uint32)
    for step, actions in enumerate(traces.transpose(3, 0, 1, 2)):
        ensure(((actions >= -1) & (actions < width)).all(), "illegal query")
        active = actions != -1
        ensure(np.array_equal(active, live != cell), "wrong stopping condition")
        ensure(
            np.array_equal(actions, np.take_along_axis(actions, anchor(live), axis=2)),
            "inconsistent action for the same evidence",
        )
        if step == budget - 1:
            before = live
            last = actions
        bit = cols[panel_index, actions]
        kept = np.where(bit & one, bit, ~bit)
        after = np.where(active, live & kept, live)
        ensure(not (active & (live == after)).any(), "repeated or constant query")
        live = after
    ensure(np.array_equal(live, stored), "wrong final survivors")

    # One record per policy and realized public state. All rows in that
    # state induce the same final action, and all are in the evaluation.
    model, owner, truth = np.where((anchor(before) == atoms) & (last != -1))
    state = before[model, owner, truth]
    choice = last[model, owner, truth]
    mult = (repeated[owner] & state) != 0
    hi = cols[owner] & state[:, None]
    lo = state[:, None] ^ hi
    legal = (hi != 0) & (lo != 0)

    def reward(s):
        # An outcome certifies all its mass iff it is one complete class.
        block = cell[owner[:, None], anchor(np.where(s > 0, s, np.uint32(1)))]
        return (block == s) * np.bitwise_count(s)

    gain = reward(hi) + reward(lo)
    exact = gain.max(1)
    unequal = (legal & (gain < exact[:, None])).any(1)
    value = gain[np.arange(len(model)), choice]
    loss = exact.astype(np.int32) - value
    ensure((loss >= 0).all(), "higher than attainable value")
    missed = loss > 0
    results = {}
    for i, label in enumerate(take):
        subset = model == i
        earned = int((live[i] == cell).sum())
        early = int((last[i] == -1).sum())
        ensure(earned == early + int(value[subset].sum()), "inconsistent success counts")
        metrics = {"trials": p * 16, "certified": earned, "early": early}
        for kind, where in (("distinct", subset & ~mult), ("repeated", subset & mult)):
            metrics[kind + "_states"] = int(where.sum())
            metrics[kind + "_unequal"] = int((where & unequal).sum())
            metrics[kind + "_miss"] = int((where & missed).sum())
            metrics[kind + "_positive_miss"] = int((where & missed & (value > 0)).sum())
            metrics[kind + "_lost_rows"] = int(loss[where].sum())
        metrics["repaired"] = earned + int(loss[subset].sum())
        ensure(metrics["repaired"] <= metrics["trials"], "broken repair")
        results[label] = metrics
    return results


def archive_records(results=RESULTS):
    files = json.loads((results / "audit/provenance/ledger.json").read_text())["archives"]
    for cohort, budget in PANELS:
        for arm in ("left", "right"):
            name = f"{cohort}-{budget}-{arm}.npz"
            data = panel(results / "paths" / name, files[name]["sha256"], budget)
            for label, metrics in data.items():
                policy, _, seed = label.partition(":")
                yield {
                    "cohort": cohort,
                    "budget": budget,
                    "arm": arm,
                    "policy": policy,
                    "seed": seed,
                    **metrics,
                }


def summarize(rows):
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        key = (row["cohort"], row["budget"], row["policy"])
        for field, value in row.items():
            if field not in ("cohort", "budget", "policy", "arm", "seed"):
                totals[key][field] += value
    for (cohort, budget, policy), data in totals.items():
        yield {
            "cohort": cohort,
            "budget": budget,
            "policy": policy,
            "gain_pp": 100 * (data["repaired"] - data["certified"]) / data["trials"],
            **data,
        }


def store(folder: Path, rows):
    for stem, records in (("traces", rows), ("trace_totals", list(summarize(rows)))):
        path = folder / (stem + ".csv")
        with path.open("x", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    store(args.folder, list(archive_records()))
