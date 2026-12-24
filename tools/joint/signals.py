"""Predict silent training exactly conditional on the initial measurement stream.

This is a NumPy reimplementation of the draw schedule and the actor before
its first nonzero advantage. It never imports the optimizer or the actor.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np

from .study import (
    BATCH,
    BUDGETS,
    LR,
    PROTOCOL,
    SEEDS,
    STEPS,
    TRAIN,
    arrays,
    digest,
    emit,
    json_text,
    panels,
    require,
)


def csv_text(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def draws(seed, n, pairs):
    primary = np.random.default_rng(seed + 934503)
    extra = np.random.default_rng(seed + 394317)
    cumulative, all_data = sha256(), sha256()
    r, width = 2 * BATCH, pairs.shape[-1]
    for i in range(STEPS):
        indices = primary.integers(len(pairs), size=BATCH)
        columns = pairs[indices].reshape(r, width)
        horizon = BUDGETS[i % 2]
        hidden = np.repeat(primary.integers(n, size=BATCH, dtype=np.uint32), 2)
        test = primary.gumbel(size=(horizon, r, width)).astype(np.float32)
        shift = 2 * int(primary.integers(1, BATCH))
        swapped = ((np.arange(r) ^ 1) + shift) % r
        set_draws = extra.logistic(size=(r, n))
        verdict_draws = extra.gumbel(size=(r, width + 2))
        event = b"".join(x.tobytes() for x in (indices, hidden, test, swapped))
        cumulative.update(event)
        all_data.update(
            event + columns.tobytes() + set_draws.tobytes() + verdict_draws.tobytes()
        )
        yield (
            indices,
            columns,
            hidden,
            test,
            set_draws,
            verdict_draws,
            cumulative.hexdigest(),
            all_data.hexdigest(),
        )


def check_tie(ones, n, scale, shock, selected):
    """Certify equal noisy scores at initialization, with exact dyadic inputs.

    The first test has uniform weights in both heads. A gap below the
    numerical tolerance must be a genuine exact tie with first-index
    selection. Keep the same guard for every nonzero gap.
    """
    weight = sum(Fraction(float(z)) for z in scale)
    exact = [
        Fraction(float(e)) + weight * 4 * int(x) * (n - int(x)) / (n * n)
        for x, e in zip(ones, shock, strict=True)
    ]
    top = max(exact)
    tied = [i for i, score in enumerate(exact) if score == top]
    require(
        len(tied) >= 2
        and selected == tied[0]
        and all(score == top or top - score > Fraction(1, 10**9) for score in exact),
        "unexplained near-tie in measurement policy",
    )
    return tied


def neutral_predictions(model, columns, rows, test, n, *, collisions=None):
    b, width = columns.shape
    history = np.full((b, 4), 255, dtype=np.uint8)
    d = np.zeros((b, n), dtype=np.int8)
    opposition = np.zeros_like(d)
    available = np.ones((b, width), bool)
    truth = np.arange(b)
    inputs = np.arange(n, dtype=np.uint32)
    matrix = (columns[:, None, :] >> inputs[None, :, None]) & 1
    theta = np.array(model["temperatures"])
    least_gap = math.inf
    for k, shock in enumerate(test):
        weights = np.exp(d[:, :, None] * theta)
        p = np.einsum("bik,bij->bjk", weights, matrix) / weights.sum(1)[:, None, :]
        action_scores = 4 * p * (1 - p) @ model["scales"][len(test) - 1 - k]
        scores = np.where(available, action_scores + shock, -np.inf)
        sorted_top = np.partition(scores, -2)[:, -2:]
        gaps = sorted_top[:, 1] - sorted_top[:, 0]
        least_gap = min(least_gap, float(gaps.min()))
        picks = scores.argmax(1)
        for i in np.flatnonzero(gaps <= 1e-9):
            require(k == 0 and gaps[i] == 0, "floating rollout too close to a tie")
            counts = matrix[i].sum(0)
            equal = check_tie(
                counts, n, model["scales"][len(test) - 1], shock[i], picks[i]
            )
            if collisions is not None:
                collisions.append(
                    dict(
                        episode_in_batch=int(i),
                        step=k,
                        selected=int(picks[i]),
                        tied=equal,
                        ones=counts.tolist(),
                        noise=shock[i].tolist(),
                        columns=columns[i].tolist(),
                    )
                )
        available[truth, picks] = False
        answers = matrix[truth, rows, picks]
        history[:, k] = picks + 128 * answers
        different = matrix[truth, :, picks] != answers[:, None]
        d += different
        opposition = 2 * opposition + different
    survivors = d == 0
    ones = (survivors[:, :, None] & (matrix == 1)).any(axis=1)
    zeros = (survivors[:, :, None] & (matrix == 0)).any(axis=1)
    count = (ones & zeros).sum(1)
    return history, d, opposition, np.maximum(1, count), least_gap


def groups(keys):
    # The smallest row index in each occupied equivalence class receives
    # a draw. Sort stable by key then propagate that index inside each run.
    order = np.argsort(keys, axis=1, kind="stable")
    aligned = np.take_along_axis(keys, order, axis=1)
    starts = np.ones_like(keys, bool)
    starts[:, 1:] = aligned[:, 1:] != aligned[:, :-1]
    at = np.maximum.accumulate(np.where(starts, np.arange(keys.shape[1]), 0), axis=1)
    reps = np.take_along_axis(order, at, axis=1)
    original = np.empty_like(order)
    np.put_along_axis(original, order, reps, axis=1)
    return starts.sum(1), original


def covered(mismatch):
    return int(np.bitwise_or.reduce(1 << mismatch.ravel(), initial=0))


def inspect(source, seed, n, pairs, steps, *, collisions=None):
    paths = [source / f"{m}-{seed}.json" for m in TRAIN]
    checked = {}
    for mode, path in zip(TRAIN, paths, strict=True):
        raw = path.with_suffix(".npz")
        record = json.loads(path.read_text())
        config = record["config"]
        require(record["archive"] == digest(raw), "raw hash mismatch")
        require(
            config["protocol"] == PROTOCOL
            and config["lr"] == LR
            and config["seed"] == seed
            and config["mode"] == mode
            and config["grad_clip"] == 1.0
            and config["baseline"] == -1.0
            and config["steps"] == steps
            and config["n"] == n
            and config["width"] == pairs.shape[-1]
            and config["batch"] == BATCH
            and tuple(config["horizons"]) == BUDGETS,
            "training configuration mismatch",
        )
        data = arrays(raw)
        hits = np.flatnonzero(data["reward"].ravel() >= 0)
        first = int(hits[0]) + 1 if len(hits) else None
        require(record["first_valid"] == first, "incorrect initial signal")
        require(
            len(record["first_gradient"]) == (64 if first is not None else 0),
            "no gradient hash",
        )
        require(
            first is not None or record["weights"] == record["initial"], "silent update"
        )
        require(
            record["initial"]["membership"] == [0.0] * 5
            and record["initial"]["verdict"] == [0.0] * 7,
            "nonuniform initial reporter",
        )
        require(
            record["progress"][-1]["parameters"] == record["weights"],
            "wrong final parameters",
        )
        require(
            [r["step"] for r in record["progress"]]
            == sorted({1, steps, *range(32, steps, 32)}),
            "incomplete training logs",
        )
        checked[mode] = dict(
            record=record,
            data=data,
            first=first,
            logs={r["step"]: r for r in record["progress"]},
            trace=sha256(),
            silent=0.0,
            neutral=0.0,
            size=Counter(),
            cover=0,
        )
    initial = checked["count"]["record"]["initial"]
    require(
        all(x["record"]["initial"] == initial for x in checked.values()),
        "optimization arms started differently",
    )
    b, width = 2 * BATCH, pairs.shape[-1]
    smallest = math.inf
    for i, batch in enumerate(draws(seed, n, pairs)):
        if i == steps:
            break
        ix, cols, truth, noise, coins, verdict, common, private = batch
        ties = []
        route, d, opposition, legal, margin = neutral_predictions(
            initial, cols, truth, noise, n, collisions=ties
        )
        if collisions is not None:
            collisions.extend(dict(seed=seed, update=i + 1, **x) for x in ties)
        smallest = min(smallest, margin)
        labels = verdict.argmax(1)
        for mode, test in checked.items():
            data = test["data"]
            require(
                np.array_equal(data["systems"][i], ix)
                and np.array_equal(data["truth"][i], truth[::2]),
                "training draws differ",
            )
            for key in ("purchase", "claims", "masks", "reward"):
                test["trace"].update(data[key][i].tobytes())
            if mode == "row":
                cardinality, representative = n, np.broadcast_to(np.arange(n), (b, n))
            else:
                cardinality, representative = groups(
                    opposition if mode == "pattern" else d
                )
            groups_per_episode = np.broadcast_to(cardinality, (b,))
            test["size"].update(groups_per_episode.tolist())
            probability = (
                np.exp2(-groups_per_episode.astype(float)) * legal / (width + 2)
            )
            test["silent"] += float(np.log1p(-probability).sum())
            test["neutral"] += float(probability.sum())
            if test["first"] is None or test["first"] > i * b:
                included = np.take_along_axis(coins, representative, axis=1) >= 0
                masks = included @ (1 << np.arange(n))
                require(
                    np.array_equal(data["purchase"][i], route)
                    and np.array_equal(data["masks"][i], masks)
                    and np.array_equal(data["claims"][i], labels),
                    "first-signal path disagreement",
                )
            # The sign certificate uses the union of mismatch counts observed
            # in accepted episodes, including valid unresolved reports.
            take = data["reward"][i] >= 0
            if take.any():
                actions = data["purchase"][i, take, : len(noise)]
                queries = np.take_along_axis(cols[take], actions & 127, axis=1)
                generated = (queries[:, :, None] >> np.arange(n, dtype=np.uint32)) & 1
                misses = (generated != (actions[:, :, None] >> 7)).sum(1)
                test["cover"] |= covered(misses)
            if i + 1 in test["logs"]:
                entry = test["logs"][i + 1]
                require(
                    entry["base_draws"] == common
                    and entry["draws"] == private
                    and entry["trace"] == test["trace"].hexdigest(),
                    "training log mismatch",
                )
                signed = np.array(entry["parameters"]["membership"]) * [
                    1,
                    -1,
                    -1,
                    -1,
                    -1,
                ]
                require(
                    np.all(signed >= 0)
                    and all(
                        (v > 0) == bool(test["cover"] >> k & 1)
                        for k, v in enumerate(signed)
                    ),
                    "unexpected inclusion update",
                )
                if mode == "frozen":
                    require(
                        all(
                            entry["parameters"][k] == initial[k]
                            for k in ("temperatures", "scales")
                        ),
                        "frozen selector changed",
                    )
    require(smallest == 0 or smallest > 1e-9, "unverified first-signal margin")
    for mode, t in checked.items():
        e = t["record"]["progress"][-1]
        duration = t["record"]["seconds"]
        yield dict(
            seed=seed,
            mode=mode,
            episodes=steps * b,
            valid=e["valid"],
            positive=e["positives"],
            first_valid=t["first"],
            covered=t["cover"],
            neutral_valid_expectation=t["neutral"],
            log10_silence=t["silent"] / math.log(10),
            mean_groups=sum(k * v for k, v in t["size"].items()) / (steps * b),
            smallest_initial_gap=smallest,
            cpu_s=duration["cpu"],
            wall_s=duration["wall"],
        )


def run(folder, pilot=False):
    n, pairs = panels("matched")
    rows = []
    collisions = []
    for seed in [107] if pilot else SEEDS:
        rows.extend(
            inspect(
                folder / "training",
                seed,
                n,
                pairs,
                8 if pilot else STEPS,
                collisions=collisions,
            )
        )
        print(
            "Verified initialization, signals, groups and schedules", seed, flush=True
        )
    emit(folder / "signals.csv", csv_text(rows))
    if not pilot:
        emit(folder / "ties.json", json_text(collisions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    run(args.folder, args.pilot)
