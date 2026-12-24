"""Independent NumPy check of every count and basis update.

This verification code uses ordinary probability derivatives. It imports
no actor, automatic differentiation, simulator, training or schedule code.
Any mismatch in the recorded behavior stops the check. The output contains
audit records only. The stored model files are never updated.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

RUNS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
TOLERANCE = 1e-8
MATCHED = "08e0d6c3f4215b4cff267cfb6b8d020eadfa11b2dbc3ab3e7515dc83a680cebc"
ROWS = np.arange(96)
DISTANCES = np.arange(5)


def confirm(condition, message):
    if not condition:
        raise ValueError(message)


def probabilities(logits):
    u = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return u / u.sum(axis=-1, keepdims=True)


def sample(logits, draws):
    action = np.argmax(logits + draws, axis=1)
    gradient = -probabilities(logits)
    gradient[ROWS, action] += 1
    return action, gradient


def flatten(weights):
    return np.array(
        [
            *weights["temperatures"],
            *(x for pair in weights["scales"] for x in pair),
            *weights["membership"],
            *weights["verdict"],
        ]
    )


def mapped(coords):
    saved = coords.copy()
    a, b, c, d, e, f, g = coords[15:]
    saved[15:] = [a - 3 * b, 4 * b, c - 3 * d, 4 * d, e - 3 * f - 4 * g, 4 * f, 8 * g]
    return saved


def replay_batch(state, aligned, table, hidden, noises, logistic, final, raw, update):
    # Every column of gradients is one derivative of the log probability
    # of the sampled full trajectory with respect to one scalar weight.
    gradients = np.zeros((96, 22))
    used = np.zeros((96, 7), bool)
    d = np.zeros((96, 16), np.int64)
    for t, gumbel in enumerate(noises):
        r = len(noises) - t
        gain_index = 2 * r
        gains = state[gain_index : gain_index + 2]
        attention = probabilities(d[:, None, :] * state[None, :2, None])
        mass = attention @ table
        feature = 4 * mass * (1 - mass)
        scores = (gains[None, :, None] * feature).sum(axis=1)
        scores[used] = -np.inf
        action, derivative = sample(scores, gumbel)
        used[ROWS, action] = True
        # derivative of the mass is the weighted covariance of count and bit
        average = (attention * d[:, None, :]).sum(axis=-1, keepdims=True)
        covariance = (attention * (d[:, None, :] - average)) @ table
        slope = 4 * (1 - 2 * mass) * covariance
        gradients[:, :2] += (derivative[:, None, :] * slope).sum(2) * gains
        gradients[:, gain_index : gain_index + 2] += (
            derivative[:, None, :] * feature
        ).sum(2)
        bits = table[ROWS, :, action]
        reading = bits[ROWS, hidden]
        confirm(
            np.array_equal(raw["purchase"][update, :, t], action + 128 * reading),
            f"measurement mismatch at update {update + 1}, step {t + 1}",
        )
        d += bits != reading[:, None]

    grouped = d[:, None, :] == DISTANCES[None, :, None]
    earliest = grouped.argmax(axis=2)
    occupied = grouped.any(axis=2)
    v = state[10:15]
    choice = v + np.take_along_axis(logistic, earliest, axis=1) >= 0
    proposed = np.take_along_axis(choice, d, axis=1)
    mask = proposed @ (1 << np.arange(16))
    confirm(
        np.array_equal(raw["masks"][update], mask), f"mask mismatch at {update + 1}"
    )
    gradients[:, 10:15] = occupied * (choice - 1 / (1 + np.exp(-v)))

    size = proposed.sum(1)
    count = (table * proposed[:, :, None]).sum(1)
    z = np.minimum(count, size[:, None] - count)
    u = 1 / np.maximum(1, size)
    if aligned:
        # Directly evaluate the alternative coordinates instead of
        # transforming the deployed gradient by a matrix multiplication.
        u = 4 * u - 3
        z = 4 * (2 * z - 1)
    a, b, c, e, f, g, w = state[15:]
    logits = np.column_stack((a + b * u, c + e * u, (f + g * u)[:, None] + w * z))
    label, delta = sample(logits, final)
    confirm(
        np.array_equal(raw["claims"][update], label),
        f"verdict mismatch at {update + 1}",
    )
    first, second = delta[:, 0], delta[:, 1]
    open_part = delta[:, 2:].sum(1)
    gradients[:, 15:] = np.column_stack(
        (
            first,
            first * u,
            second,
            second * u,
            open_part,
            open_part * u,
            (z * delta[:, 2:]).sum(1),
        )
    )

    # Reconstruct the scalar reward after the claim has been made.
    survivors = d == 0
    possible = np.logical_and(
        survivors[:, :, None], table != table[ROWS, hidden, None, :]
    ).any(1)
    resolved = ~possible.any(1)
    ok = np.where(
        resolved,
        label == (survivors.sum(1) > 1),
        (label >= 2) & possible[ROWS, np.maximum(0, label - 2)],
    ) & (proposed == survivors).all(1)
    reward = np.where(ok, resolved.astype(np.int64), -1)
    confirm(
        np.array_equal(reward, raw["reward"][update]),
        f"reward mismatch at {update + 1}",
    )
    direction = (gradients * (reward + 1)[:, None]).mean(0)
    return direction * min(1, 1 / (np.linalg.norm(direction) + 1e-6))


def verify(folder, seed, design, population):
    root = folder if design == "count" else folder / "basis"
    path = root / "training" / f"{design}-{seed}.json"
    data = json.loads(path.read_text())
    cfg = data["config"]
    confirm(
        cfg["data"] == MATCHED
        and cfg["seed"] == seed
        and cfg["mode"] == design
        and cfg["steps"] == 384
        and cfg["batch"] == 48
        and cfg["horizons"] == [3, 4]
        and cfg["baseline"] == -1
        and cfg["lr"] == 0.06
        and cfg["grad_clip"] == 1
        and [r["step"] for r in data["progress"]] == [1, *range(32, 385, 32)],
        "unexpected schedule or missing checkpoint",
    )
    trace = path.with_suffix(".npz")
    confirm(
        data["archive"] == sha256(trace.read_bytes()).hexdigest(),
        "training file changed",
    )
    with np.load(trace, allow_pickle=False) as f:
        raw = {k: v for k, v in f.items()}
    target = {entry["step"]: entry for entry in data["progress"]}
    state = flatten(data["initial"])
    confirm(
        state.shape == (22,) and np.all(state[10:] == 0), "different initial parameters"
    )
    first = np.zeros(22)
    second = np.zeros(22)
    original = np.random.default_rng(seed + 934503)
    report = np.random.default_rng(seed + 394317)
    peak = 0.0
    for update in range(384):
        idx = original.integers(len(population), size=48)
        columns = population[idx].reshape(96, 7)
        row = original.integers(16, size=48, dtype=np.uint32)
        confirm(
            np.array_equal(raw["systems"][update], idx)
            and np.array_equal(raw["truth"][update], row),
            "draw or truth mismatch",
        )
        gumbel = original.gumbel(size=(3 + update % 2, 96, 7)).astype(np.float32)
        original.integers(1, 48)  # maintain the primary stream's shuffle
        logistic = report.logistic(size=(96, 16))
        final = report.gumbel(size=(96, 9))
        t = ((columns[:, None, :] >> np.arange(16)[None, :, None]) & 1).astype(float)
        grad = replay_batch(
            state,
            design == "basis",
            t,
            row.repeat(2),
            gumbel,
            logistic,
            final,
            raw,
            update,
        )
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        step = update + 1
        state += (
            0.06
            * (first / (1 - 0.9**step))
            / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
        if step not in target:
            continue
        expected = flatten(target[step]["parameters"])
        actual = mapped(state) if design == "basis" else state
        error = np.max(np.abs(actual - expected))
        if design == "basis":
            error = max(error, np.max(np.abs(state[15:] - target[step]["coordinates"])))
        confirm(error < TOLERANCE, f"update {step} differs by {error}")
        peak = max(peak, float(error))
    confirm(data["weights"] == target[384]["parameters"], "wrong checkpoint")
    print(seed, design, "maximum absolute error", peak, flush=True)
    return dict(
        seed=seed,
        mode=design,
        updates=384,
        episodes=36864,
        checkpoints=len(target),
        tolerance=TOLERANCE,
        matched_archive=data["archive"],
    )


def run(folder):
    path = Path(__file__).resolve().parents[2] / "results/datasets/matched.jsonl.gz"
    confirm(sha256(path.read_bytes()).hexdigest() == MATCHED, "different training pool")
    with gzip.open(path, "rt") as src:
        population = np.array(
            [
                [item["columns"][a] for a in ("left", "right")]
                for item in map(json.loads, src)
            ],
            np.uint32,
        )
    confirm(population.shape == (1536, 2, 7), "different population")
    start = time.process_time()
    checks = [
        verify(folder, seed, mode, population)
        for seed in RUNS
        for mode in ("count", "basis")
    ]
    print(
        "analytical verification CPU seconds", time.process_time() - start, flush=True
    )
    receipt = folder / "derivatives.json"
    encoded = json.dumps(checks, sort_keys=True, indent=2) + "\n"
    if receipt.exists():
        confirm(receipt.read_text() == encoded, "wrong derivative receipt")
    else:
        with receipt.open("x") as f:
            f.write(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
