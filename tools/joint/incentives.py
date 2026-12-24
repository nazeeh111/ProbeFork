"""Exact check of incentive conflict conditional on a fixed learned reporter."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np

from probefork import Observation, Panel, Table, verify
from probefork.realize import circuit

from .portable import JointPolicy
from .signals import csv_text
from .study import (
    BUDGETS,
    ROOT,
    SEEDS,
    archive,
    arrays,
    emit,
    json_text,
    panels,
    require,
)
from .tables import bounds

ORDERS = ("S_R", "R_S", "S_P", "P_S")
SCALE = 64


@cache
def layer(width, h):
    """All partial assignments after h purchases as (purchased mask, answer mask)."""
    return tuple(
        (t, a)
        for t in range(1 << width)
        if t.bit_count() == h
        for a in range(1 << width)
        if a & t == a
    )


@cache
def children(width, h):
    index = {v: i for i, v in enumerate(layer(width, h + 1))}
    return np.asarray(
        [
            [
                (index[t | 1 << j, x], index[t | 1 << j, x | 1 << j])
                for j in range(width)
                if not t >> j & 1
            ]
            for t, x in layer(width, h)
        ],
        np.int32,
    )


def terminal_code(reader, s, k, first):
    """Classify exact-set proposals by size and largest available minority count.

    s is the number of survivors, k is the largest minority, and first
    indicates whether column zero splits. A measured column has minority
    zero, so a negative separator coefficient always prefers a bad witness.
    """
    a, b, c, d, e, f, g = reader.verdict
    if not s:
        return (0, 0)
    scores = [a * s + b, c * s + d, (e + max(0, g) * k) * s + f]
    verdict = scores.index(max(scores))
    if k == 0:
        success = verdict == int(s > 1)
        return (int(success), 1 if success else -1)
    witness = g > 0 or (g == 0 and first)
    return 0, 0 if verdict == 2 and witness else -1


def values(n, cols, readers, h):
    width = cols.shape[1]
    require(n < SCALE // 2 and h <= 4 and h >= 1, "unsupported lexicographic packing")
    bits = (cols[:, :, None] >> np.arange(n, dtype=np.uint32)) & 1
    words = np.sum(
        bits << np.arange(width, dtype=np.uint32)[None, :, None], axis=1, dtype=np.uint32
    )
    tests, answers = np.asarray(layer(width, h), np.uint32).T
    distances = np.bitwise_count((words[:, None, :] ^ answers[:, None]) & tests[:, None])
    populated = np.bitwise_or.reduce(np.uint8(1) << distances, axis=2)
    alive = distances == 0
    size = alive.sum(2, dtype=np.int16)
    ones = np.matmul(alive.astype(np.int16), bits.astype(np.int16).transpose(0, 2, 1))
    minority = np.minimum(ones, size[:, :, None] - ones)
    largest = minority.max(2)
    initial = (minority[:, :, 0] > 0).astype(int)
    available = size * (largest == 0)
    result = []
    for reader in readers:
        wrong = sum(1 << d for d, x in enumerate(reader.membership) if (x >= 0) != (d == 0))
        exact = (populated & wrong) == 0
        lookup = np.array(
            [
                [
                    [terminal_code(reader, s, k, first) for first in (0, 1)]
                    for k in range(n // 2 + 1)
                ]
                for s in range(n + 1)
            ],
            np.int16,
        )
        credit = lookup[size, largest, initial]
        positives = size * credit[:, :, 0] * exact
        reward = size * np.where(exact, credit[:, :, 1], np.int16(-1))
        result.append(
            np.stack(
                (
                    available * SCALE + reward,
                    reward * SCALE + available,
                    available * SCALE + positives,
                    positives * SCALE + available,
                ),
                axis=-1,
            )
        )
    return np.stack(result, axis=2)


def optimize(n, cols, readers, h):
    """Propagate independent objective pairs in packed integer arithmetic."""
    v = values(n, cols, readers, h)
    for level in range(h - 1, -1, -1):
        transitions = children(cols.shape[1], level)
        updated = None
        for lo, hi in transitions.transpose(1, 2, 0):
            scores = v[:, lo] + v[:, hi]
            updated = scores if updated is None else np.maximum(updated, scores)
        v = updated
    packed = v[:, 0]
    major = (packed + SCALE // 2) // SCALE
    return np.stack((major, packed - major * SCALE), axis=-1)


def explicit(t, reporter, horizon):
    """Independent recursive cross-check on actual survivor sets and transcripts."""

    @cache
    def branch(questions):
        assigned = dict(questions)
        if len(assigned) == horizon:
            s = t.survivors(questions)
            report = reporter(Observation(t, questions, 0))
            valid = verify(t, questions, report, budget=horizon)
            purchase = report.verdict != "unresolved"
            count = s.bit_count()
            signal = count if not t.splitters(s) else 0
            pos = count if valid and purchase else 0
            reward = pos if valid else -count
            return ((signal, reward), (reward, signal), (signal, pos), (pos, signal))
        valid = []
        keep = t.survivors(questions)
        for j in range(t.m):
            if j in assigned:
                continue
            upper = keep & t.columns[j]
            parts = [
                branch(tuple(sorted((*questions, (j, b)))))
                for b, side in enumerate((keep ^ upper, upper))
                if side
            ]
            valid.append(
                tuple(tuple(map(sum, zip(*vals, strict=True))) for vals in zip(*parts, strict=True))
            )
        return tuple(map(max, zip(*valid, strict=True)))

    return branch(())


def metrics(scores, n):
    # Each leading dimension is seed, apparatus, arm, budget.
    signal = scores[..., 0, 0]
    reward = scores[..., 1, 0]
    positives = scores[..., 3, 0]
    require(
        np.array_equal(signal, scores[..., 2, 0])
        and np.all(signal >= positives)
        and np.all(positives >= reward)
        and np.all(signal <= n)
        and np.all(reward >= -n),
        "inconsistent optima",
    )
    lost = signal - scores[..., 1, 1]
    penalty = reward - scores[..., 0, 1]
    censored = signal - scores[..., 3, 1]
    nominal = positives - scores[..., 2, 1]
    require(
        np.all(lost >= 0)
        and np.all(censored >= 0)
        and np.array_equal(lost > 0, penalty > 0)
        and np.array_equal(censored > 0, nominal > 0),
        "inconsistent conflict direction",
    )
    return dict(
        ideal=signal / n,
        best_signed=reward / n,
        best_positive=positives / n,
        feasible_at_signed=scores[..., 1, 1] / n,
        feasible_at_positive=scores[..., 3, 1] / n,
        lost_at_signed=lost / n,
        lost_at_positive=censored / n,
        cost=penalty / n,
        signed_conflict=lost > 0,
        positive_conflict=censored > 0,
        penalty_only=(lost > 0) & (censored == 0),
    )


def oracle_comparison(pairs):
    full = []
    for b in BUDGETS:
        counts = []
        for i, key in enumerate(("left", "right")):
            path = ROOT / "results/paths" / f"optics-{b}-{key}.npz"
            with np.load(path, allow_pickle=False) as f:
                require(np.array_equal(pairs[:, i, :], f["columns"]), "unrelated public table")
                counts.append(f["q"][:, 0])
        full.append(np.stack(counts, axis=1))
    return np.stack(full, axis=2)


def calculate(folder):
    n, pairs = panels("optics")
    readers = [
        JointPolicy(json.loads((folder / "deploy" / f"{s}.json").read_text())["count"])
        for s in SEEDS
    ]
    terms = pairs.reshape(-1, pairs.shape[2])
    horizon_values = []
    for h in BUDGETS:
        all_menus = np.concatenate(
            [optimize(n, terms[b : b + 32], readers, h) for b in range(0, len(terms), 32)]
        )
        horizon_values.append(all_menus.reshape(len(pairs), 2, len(SEEDS), 4, 2))
    outcome = np.stack(horizon_values, axis=3).transpose(2, 0, 1, 3, 4, 5)
    external = oracle_comparison(pairs)
    require((outcome[..., 0, 0] == external).all(), "reference planner disagreement")
    for i, (seed, agent) in enumerate(zip(SEEDS, readers, strict=True)):
        raw = arrays(folder / "evaluation" / f"optics-{seed}.npz")
        require(
            raw["names"][0] == "count"
            and np.all(raw["reward"][0].sum(-1) <= outcome[i, ..., 1, 0])
            and np.all((raw["reward"][0] > 0).sum(-1) <= outcome[i, ..., 3, 0]),
            "optimizer dominated by a deployed policy",
        )
        test = (27 * i) % len(pairs)
        for a in range(2):
            t = Table(n, tuple(map(int, pairs[test, a])))
            for j, h in enumerate(BUDGETS):
                direct = explicit(t, agent, h)
                require(
                    np.array_equal(outcome[i, test, a, j], direct), "reference recursion differs"
                )
        print("Checked reporter", seed, "system", test, flush=True)
    archive(
        folder / "conflict/optima.npz",
        values=outcome,
        orders=np.asarray(ORDERS),
        seeds=np.asarray(SEEDS),
        budgets=np.asarray(BUDGETS),
        columns=pairs,
    )
    summary = []
    seedwise = []
    for name, vals in metrics(outcome, n).items():
        reduced = vals.astype(float).mean((2, 3))
        lo, hi = bounds(reduced)
        summary.append(
            dict(
                metric=name,
                estimate=reduced.mean(),
                lo=lo,
                hi=hi,
                systems=len(pairs),
                seeds=len(SEEDS),
            )
        )
        for seed, values_per_system in zip(SEEDS, reduced, strict=True):
            seedwise.append(dict(seed=seed, metric=name, mean=values_per_system.mean()))
    emit(folder / "conflict/summary.csv", csv_text(summary))
    emit(folder / "conflict/seedwise.csv", csv_text(seedwise))


def witnesses(reader, *, verilog=False):
    rows = [(i & 7) | (((i ^ (i >> 1)) & 1) << 3) for i in range(16)]
    cases = {
        "informative": (Table(5, (3, 20, 24)), 1),
        "balanced": (
            Table(
                16, tuple(sum(((w >> j) & 1) << i for i, w in enumerate(rows)) for j in range(4))
            ),
            3,
        ),
    }
    out = {}
    for name, (t, b) in cases.items():
        counts = explicit(t, reader, b)
        fast = optimize(t.n, np.array([t.columns], np.uint32), [reader], b)[0, 0]
        require(np.array_equal(fast, counts), "test witness calculation")
        device, probes = circuit(t)
        panel = Panel.from_dict(dict(**device, probes=probes, invert=[0] * t.m))
        require(panel.compile() == t, "circuit realization mismatch")
        if verilog:
            from tools.verilog_replay import replay

            require(
                replay(panel.as_dict()) == [list(w) for w in t.rows()], "HDL reconstruction failed"
            )
        records = []
        for order in [(0,), (1,), (2,)] if b == 1 else [(0, 1, 2), (0, 1, 3)]:
            leaves = {}
            for truth in range(t.n):
                history = tuple((test, panel.read(truth, test)) for test in order)
                if history in leaves:
                    continue
                claim = reader(Observation(t, history, 0))
                leaves[history] = dict(
                    history=history,
                    proposal=asdict(claim),
                    valid=verify(t, history, claim, budget=b),
                    warranted=t.survivors(history),
                    solved=not t.splitters(t.survivors(history)),
                )
            records.append(dict(order=order, leaves=list(leaves.values())))
        out[name] = dict(
            panel=panel.as_dict(),
            budget=b,
            orders=ORDERS,
            optima=counts,
            fixed=records,
            verilog=verilog,
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--examples", action="store_true", help="check the constructed examples only")
    p.add_argument("--verilog", action="store_true", help="also check the examples using Icarus")
    args = p.parse_args()
    if args.examples:
        actor = JointPolicy(json.loads((args.folder / "deploy/101.json").read_text())["count"])
        result = witnesses(actor, verilog=args.verilog)
        require(
            result["informative"]["optima"] == ((2, -2), (0, 0), (2, 0), (0, 2)),
            "unexpected all-informative example",
        )
        require(
            result["balanced"]["optima"] == ((16, -16), (0, 0), (16, 0), (0, 16)),
            "unexpected balanced example",
        )
        if args.verilog:
            emit(args.folder / "conflict/examples.json", json_text(result))
        for k, v in result.items():
            print(k, v["optima"], flush=True)
    else:
        calculate(args.folder)


if __name__ == "__main__":
    main()
