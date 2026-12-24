"""Replay final-purchase counterexamples with stable feature evaluation."""

from __future__ import annotations

import json
import struct
from functools import cache

import numpy as np

from probefork import Oracle, Selector, Table

from .bounds import EVIDENCE, LIMITED, MODELS, TRAINED, scores, table
from .examples import branches, challenge, gain, padding
from .model import ensure


def tree(t, budget=3):
    """Enumerate every reachable choice set down to one remaining test."""
    agent = Selector(t)
    states = {}

    def visit(s, h):
        if (s, h) in states:
            return
        states[s, h] = {}
        for j in t.splitters(s):
            v = agent.features(s, h, j)
            states[s, h][j] = tuple(
                struct.pack("<34f", *x) for x in [v, (*v[:20], *([0] * 12), *v[32:])]
            )
            if h > 1:
                a = s & t.columns[j]
                visit(a, h - 1)
                visit(s ^ a, h - 1)

    visit(t.full, budget)
    return states


def cache_bank(folder, states, write, replay, *, name="handoff"):
    """Use the same floating-point logit for every occurrence of an input."""
    path = folder / f"{name}.npz"
    unique = sorted({x for actions in states.values() for pair in actions.values() for x in pair})
    raw = np.frombuffer(b"".join(unique), dtype="<f4").reshape(-1, 34).copy()
    code = {v: i for i, v in enumerate(unique)}
    if write:
        logits = scores(raw)
        with path.open("xb") as stream:
            np.savez_compressed(stream, bank=raw, logits=logits, labels=MODELS)
    else:
        with np.load(path, allow_pickle=False) as data:
            ensure(
                np.array_equal(raw, data["bank"]) and tuple(data["labels"]) == MODELS,
                "changed handoff inputs",
            )
            logits = data["logits"]
        if replay:
            ensure(np.array_equal(scores(raw), logits), "changed handoff logits")
    ensure(
        logits.shape == (len(MODELS), len(unique)) and np.isfinite(logits).all(),
        "invalid handoff scores",
    )
    return code, logits


def challenge_scores(folder, write=False, replay=False):
    t = challenge()
    optimum = Oracle(t)
    states = tree(t)
    code, logits = cache_bank(folder, states, write, replay)
    rows = []
    for label, limited, y in zip(MODELS, LIMITED, logits, strict=True):

        def best(s, h, y=y, idx=int(limited)):
            return {j: float(y[code[pair[idx]]]) for j, pair in states[s, h].items()}

        @cache
        def play(kind, s, h):
            if s in t.blocks:
                return s.bit_count()
            if h == 0:
                return 0
            choices = best(s, h)

            def total(j, rule):
                left = s & t.columns[j]
                return play(rule, left, h - 1) + play(rule, s ^ left, h - 1)

            if kind == "optimistic":
                # An oracle chooses all earlier actions. On the last purchase
                # it may even choose among tied learned maxima separately at
                # each state, more freedom than a single global priority.
                return max(
                    total(j, kind)
                    for j, v in choices.items()
                    if h > 1 or v == max(choices.values())
                )
            if kind == "direct":
                return total(max(choices, key=choices.get), kind)

            def score(j):
                left = s & t.columns[j]
                return (total(j, "direct"), min(left.bit_count(), (s ^ left).bit_count()))

            return total(max(choices, key=score), kind)

        row = {"policy": label}
        forced = bound = 0
        differences = []
        for name, s in zip(("00", "01", "10", "11"), branches(t), strict=True):
            props = best(s, 1)
            payoffs = {j: gain(t, s, j) for j in props}
            chosen = max(props, key=props.get)
            forced += payoffs[chosen]
            bound += max(payoffs[j] for j, v in props.items() if v == max(props.values()))
            row["action_" + name] = chosen
            row["gain_" + name] = payoffs[chosen]
            if min(payoffs.values()) != max(payoffs.values()):
                peak = max(payoffs.values())
                gap = max(v for j, v in props.items() if payoffs[j] == peak) - max(
                    v for j, v in props.items() if payoffs[j] < peak
                )
                differences.append(gap)
                row["gap_" + name] = gap
        direct, upper, rollout = [
            play(strategy, t.full, 3) for strategy in ("direct", "optimistic", "step")
        ]
        ensure(
            direct <= upper <= optimum.value(3).solved and direct <= rollout <= 9,
            "bad score ordering",
        )
        row.update(
            forced=forced,
            forced_upper=bound,
            direct=direct,
            optimistic=upper,
            rollout=rollout,
            worst_gap=min(differences),
        )
        rows.append(row)
    trained = [row for row, flag in zip(rows, TRAINED, strict=True) if flag]
    ensure(
        len(trained) == 60 and max(r["forced_upper"] for r in trained) < 9,
        "the common challenge no longer defeats all trained scores",
    )
    table(rows, folder / "handoff.csv", write)
    return {
        "trained_max_forced": max(r["forced_upper"] for r in trained),
        "min_forced_clearance": -max(r["worst_gap"] for r in trained),
        "direct_optimal": sum(r["direct"] == 9 for r in trained),
        "optimistic_optimal": sum(r["optimistic"] == 9 for r in trained),
        "rollout_optimal": sum(r["rollout"] == 9 for r in trained),
    }


def dormant(folder, write=False):
    """Keep rows, first purchases and all informative suffix tests fixed."""
    original = padding()
    rows = []
    for width in (6, 7, 8):
        t = Table(16, original.columns[:width])
        s = t.survivors(((3, 0), (4, 0), (5, 0)))
        ensure(t.splitters(s) == (0, 1, 2) and s == 31, "different active measurements")
        agent = Selector(t)
        with np.load(folder / f"width{width}.npz", allow_pickle=False) as saved:
            ensure(tuple(saved["labels"]) == MODELS, "policy labels")
            index = {x.tobytes(): i for i, x in enumerate(saved["bank"].astype("<f4"))}
            for name, limited, y in zip(MODELS, LIMITED, saved["logits"], strict=True):
                values = []
                for j in t.splitters(s):
                    v = list(agent.features(s, 1, j))
                    if limited:
                        v[20:32] = [0] * 12
                    values.append(float(y[index[struct.pack("<34f", *v)]]))
                top = values.index(max(values))
                rows.append(
                    {
                        "policy": name,
                        "width": width,
                        "score_0": values[0],
                        "score_1": values[1],
                        "score_2": values[2],
                        "gap": values[2] - max(values[:2]),
                        "action": top,
                        "gain": gain(t, s, top),
                    }
                )
    table(rows, folder / "padding.csv", write)
    selected = [r for r in rows if r["policy"] == "grid:179"]
    ensure([r["gain"] for r in selected] == [1, 0, 1], "lost dormant-column reversal")
    return {"padding_gap_grid179": [r["gap"] for r in selected]}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path)
    p.add_argument("--weights", action="store_true")
    args = p.parse_args()
    folder = args.write or EVIDENCE
    print(
        json.dumps(
            {
                **challenge_scores(folder, bool(args.write), args.weights),
                **dormant(folder, bool(args.write)),
            },
            indent=2,
        )
    )
