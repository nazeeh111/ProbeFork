"""Stratify errors by whether any affordable subset could expose the rival."""

from __future__ import annotations

from collections import defaultdict
import csv
import gzip
from itertools import combinations
import json

import numpy as np

from .devices import DESIGNS, PEER, require
from .systems import COUNTS, ROLES, cases, pack
from .tables import groups, read_archive, save_rows, words


def mask(js):
    return sum(1 << j for j in js)


def matches(table, word, tests):
    return [i for i, y in enumerate(table) if not (y ^ word) & tests]


def smallest(table, word, goal):
    """Return the lexicographically first smallest witness, or None."""
    if matches(table, word, 127) != goal:
        return None
    for h in range(8):
        for js in combinations(range(7), h):
            if matches(table, word, mask(js)) == goal:
                return js
    raise ValueError("missing full-menu witness")


def witness(item, side):
    table = words(item["columns"][side])
    good = item["groups"].index(0)
    nominal = table[good]
    block = matches(table, nominal, 127)
    tests = smallest(table, nominal, block)
    record = dict(
        id=item["id"] + "/" + side,
        healthy=good,
        healthy_class=block,
        healthy_tests=tests,
        regime=item["regime"],
    )
    if item["design"] in PEER:
        rival = mask(j for j, b in enumerate(item["peer"][side]) if b)
        record.update(
            rival=rival,
            matches=matches(table, rival, 127),
            contradiction=smallest(table, rival, []),
        )
    return record


def state(record, h):
    if record["matches"]:
        return "matches_healthy" if record["healthy"] in record["matches"] else "matches_fault"
    if len(record["contradiction"]) > h:
        return "out_of_budget"
    return "refutable"


def rates(data, records):
    paths = data["traces"]
    masks = np.where(paths < 0, 0, 1 << paths.astype(np.int32).clip(min=0)).sum(-1)
    nominal = np.array([words(tuple(map(int, c))) for c in data["columns"]])
    rival = np.array([r["rival"] for r in records])[:, None]
    # A row reaches the rival's leaf exactly when they agree on every test
    # bought along that row's path. Find all such rows without walking the tree.
    shared = ((nominal ^ rival) & masks) == 0
    survivors = (shared << np.arange(16)).sum(-1)
    require((survivors > 0).all(), "empty rival leaf")
    require(np.all(~shared | (survivors[:, :, None] == data["live"])), "rival leaf disagreement")
    certified = (shared & (data["live"] == data["cell"])).any(2)
    healthy = np.array([r["healthy"] for r in records])
    present = (survivors >> healthy & 1) != 0
    blamed = certified & ~present
    return dict(
        blamed=blamed,
        single=blamed & (np.bitwise_count(survivors) == 1),
        unresolved=~certified,
        healthy_excluded=~present,
    )


def run(folder):
    with gzip.open(folder / "reference.jsonl.gz", "rt") as f:
        minimum = {
            (r["id"] + "/" + r["role"], r["budget"]): r["minimum"]
            for r in map(json.loads, f)
            if "minimum" in r
        }
    with (folder / "policies.csv").open() as f:
        control = {
            (r["design"], r["regime"], int(r["budget"]), r["policy"]): float(r["false_fault"])
            for r in csv.DictReader(f)
            if r["design"] in PEER and r["budget"] != "avg"
        }
    output = []
    evidence = []
    bins = defaultdict(list)
    samples = defaultdict(int)
    for design in DESIGNS:
        records = [
            witness(r, side)
            for r in cases(folder)
            if r["design"] == design
            for side in ROLES[r["regime"]]
        ]
        evidence.extend(records)
        if design not in PEER:
            continue
        for h in (3, 4):
            d = read_archive(folder / f"{design}-{h}.npz")
            roster = groups(d["names"].tolist())
            require([r["id"] for r in records] == d["ids"].tolist(), "different case order")
            for r in records:
                size = None if r["contradiction"] is None else len(r["contradiction"])
                require(size == minimum[r["id"], h], "independent contradiction size failed")
            metrics = rates(d, records)
            for mode in COUNTS:
                ids = [i for i, r in enumerate(records) if r["regime"] == mode]
                categories = sorted(set(state(records[i], h) for i in ids))
                for label in categories:
                    idx = [i for i in ids if state(records[i], h) == label]
                    samples[mode, h, label] += len(idx)
                    for method, sel in roster.items():
                        for key, values in metrics.items():
                            bins[mode, h, label, method, key].extend(
                                values[sel][:, idx].mean(0).tolist()
                            )
                for method, sel in roster.items():
                    result = metrics["blamed"][sel][:, ids].mean()
                    require(
                        abs(result - control[design, mode, h, method]) < 1e-10,
                        "independent false-attribution rate failed",
                    )
    for (mode, h, label), count in sorted(samples.items()):
        for method in roster:
            fields = {}
            for key in metrics:
                v = bins[mode, h, label, method, key]
                require(len(v) == count, "missing menu")
                fields[key] = f"{np.mean(v):.12g}"
            output.append(
                dict(regime=mode, budget=h, category=label, menus=count, policy=method, **fields)
            )
    pack(folder / "witnesses.jsonl.gz", evidence)
    save_rows(folder / "risk.csv", output)
    print(
        len(evidence),
        "minimum healthy-class witnesses and",
        sum(samples.values()),
        "arithmetic menu-budget cases checked",
        flush=True,
    )
