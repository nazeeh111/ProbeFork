"""Map the same scored truths and purchases to complete external fault libraries."""

from __future__ import annotations

from collections import Counter
from functools import cache
import gzip
import json

import numpy as np

from probefork import Oracle, Table

from .devices import DESIGNS, require
from .systems import COUNTS, ROLES, cases, pack
from .tables import average, groups, read_archive, save_rows, words as sample_words


def optimum(full, target):
    """Integer DP with positive weights only on the 16 sampling rows."""
    weights = Counter(target)
    root = tuple(sorted(set(full)))

    @cache
    def best(state, h):
        if len(state) == 1:
            return weights[state[0]]
        if not h:
            return 0
        top = 0
        for bit in range(7):
            left = tuple(x for x in state if not x >> bit & 1)
            if not left or len(left) == len(state):
                continue
            right = tuple(x for x in state if x >> bit & 1)
            top = max(top, best(left, h - 1) + best(right, h - 1))
        return top

    # Independent uniform reduction. One extra certified positive row must
    # outweigh every combination of additional distinct zero-weight words.
    background = sorted(set(full).difference(target))
    multiplier = len(background) + 1
    padded = list(target) * multiplier + background
    columns = tuple(sum(((word >> k) & 1) << i for i, word in enumerate(padded)) for k in range(7))
    planner = Oracle(Table(len(padded), columns))
    result = {}
    for h in (3, 4):
        result[h] = best(root, h)
        require(planner.value(h).solved // multiplier == result[h], "expanded optimum mismatch")
    return result


def support_sizes(full, target):
    """Count agreeing rivals by subset zeta transform on disagreement masks."""
    hist = np.zeros((16, 128), dtype=np.int32)
    x = np.asarray(full, dtype=np.int32)
    for i, w in enumerate(target):
        hist[i] = np.bincount(w ^ x, minlength=128)
    for k in range(7):
        pairs = hist.reshape(16, -1, 2, 1 << k)
        pairs[:, :, 1] += pairs[:, :, 0]
    # With measured set M, all allowable disagreements lie in its complement.
    return hist[:, ::-1]


def regrade(data, tasks, expanded, optima):
    masks = np.where(data["traces"] < 0, 0, 1 << data["traces"].astype(np.int32).clip(min=0)).sum(3)
    original = data["live"] == data["cell"][None, :, :]
    recorded = np.bitwise_count(data["live"])
    full = np.empty_like(recorded, dtype=np.int32)
    exact = np.empty_like(recorded, dtype=np.int32)
    oracle = []
    for j, (row, side) in enumerate(tasks):
        key = row["id"] + "/" + side
        require(key == data["ids"][j], "wrong deployment")
        words = expanded[key]
        target = [words[g] for g in row["groups"]]
        require(tuple(target) == sample_words(row["columns"][side]), "selected hypotheses changed")
        table = support_sizes(words, target)
        full[:, j] = table[np.arange(16), masks[:, j]]
        exact[:, j] = table[:, 127]
        if key not in optima:
            optima[key] = optimum(words, target)
        oracle.append(optima[key][data["traces"].shape[-1]])
    top = np.broadcast_to(np.array(oracle), original.shape[:2])
    updated = full == exact
    accepted = original & (full == recorded)
    unique = original & (recorded == 1)
    require((full >= recorded).all() and (full >= exact).all(), "lost a candidate")
    require(not (updated & ~original).any(), "gained a certificate via more rivals")
    require(not (accepted & ~updated).any(), "old report accepted on an open set")
    require(
        (updated.sum(2) <= top).all() and (top <= data["q"][:, 0]).all(),
        "expanded-support bound failed",
    )
    return dict(
        original=original.mean(2),
        expanded=updated.mean(2),
        preserved=accepted.mean(2),
        lost_resolution=(original & ~updated).mean(2),
        incomplete_claim=(updated & ~accepted).mean(2),
        was_unique=unique.mean(2),
        unique=(updated & (full == 1)).mean(2),
        unique_to_tie=(unique & updated & (full > 1)).mean(2),
        unique_to_open=(unique & ~updated).mean(2),
        support=full.mean(2),
        expanded_opt=top / 16,
        original_opt=np.broadcast_to(data["q"][:, 0], top.shape) / 16,
        final_classes=exact.mean(2),
    )


def run(folder):
    with gzip.open(folder / "expanded.jsonl.gz", "rt") as f:
        archive = list(map(json.loads, f))
    expanded = {r["id"]: r["words"] for r in archive}
    rows = list(cases(folder))
    optima = {}
    values, reporting = {}, []
    for name in DESIGNS:
        tasks = [(r, role) for r in rows if r["design"] == name for role in ROLES[r["regime"]]]
        for b in (3, 4):
            data = read_archive(folder / f"{name}-{b}.npz")
            roster = groups(data["names"].tolist())
            scores = regrade(data, tasks, expanded, optima)
            for kind in COUNTS:
                ix = [j for j, (row, _) in enumerate(tasks) if row["regime"] == kind]
                for method, sel in roster.items():
                    values[name, kind, b, method] = {
                        k: float(v[sel][:, ix].mean()) for k, v in scores.items()
                    }
        print("Expanded", name, len(optima), "optima pairs", flush=True)
    require(len(optima) == len(archive), "extra expanded problem")
    pack(
        folder / "expanded_optima.jsonl.gz",
        [dict(id=k, b3=v[3], b4=v[4]) for k, v in optima.items()],
    )
    for name in (*DESIGNS, "all"):
        for kind in COUNTS:
            for b in (3, 4, "avg"):
                for method in roster:
                    key = name, kind, b, method
                    if name == "all":
                        values[key] = average([values[n, kind, b, method] for n in DESIGNS])
                    elif b == "avg":
                        values[key] = average([values[name, kind, h, method] for h in (3, 4)])
                    reporting.append(
                        dict(
                            design=name,
                            regime=kind,
                            budget=b,
                            policy=method,
                            **{k: f"{v:.12g}" for k, v in values[key].items()},
                        )
                    )
    save_rows(folder / "expansion.csv", reporting)
