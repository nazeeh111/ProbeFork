"""Analytic gradients for the five score assignments in both coordinate systems.

The draw protocol, checkpoint conventions and idea of using direct
probability derivatives follow tools/joint/gradients.py. This routine
reconstructs each measurement, feedback bit and optimizer state in NumPy,
without invoking the original actor, reward routine or automatic
differentiation. The initial arrays come from the pinned joint archive.
"""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np

from .common import (
    BASES,
    JOINT,
    ROOT,
    SEEDS,
    TRAINING_POOL,
    VARIANTS,
    arrays,
    check_log,
    digest,
    get_pins,
    records,
    require,
)

WINDOWS = (1, *range(32, 385, 32))
LIMIT = 1e-8
SPEC = {
    "truth": ((384, 48), np.uint8),
    "systems": ((384, 48), np.uint16),
    "claims": ((384, 96), np.uint8),
    "masks": ((384, 96), np.uint16),
    "purchase": ((384, 96, 4), np.uint8),
    "available": ((384, 96), np.int8),
    "reward": ((384, 96), np.int8),
}
INDEX = np.arange(96)
IDS = np.arange(16, dtype=np.uint32)
POWERS = 2**IDS
GROUPS = np.arange(5)[:, None]


def vector(weights):
    keys = ("temperatures", "scales", "membership", "verdict")
    require(set(weights) == set(keys), "unknown learned parameters")
    values = [np.asarray(weights[k], dtype=float) for k in keys]
    require([v.shape for v in values] == [(2,), (4, 2), (5,), (7,)], "parameter dimensions")
    flat = np.concatenate([v.ravel() for v in values])
    require(np.isfinite(flat).all(), "non-finite learned parameters")
    return flat


def convert(coords):
    """Convert only the stored parameters. Score derivatives use transformed features."""
    a, b, c, d, e, f, g = coords[15:]
    return np.r_[coords[:15], a - 3 * b, 4 * b, c - 3 * d, 4 * d, e - 3 * f - 4 * g, 4 * f, 8 * g]


def pool():
    values = []
    for j, obj in enumerate(records(TRAINING_POOL)):
        require(
            obj["id"] == f"matched-{j:05d}" and obj["domain"] == "circuit", "unexpected circuit"
        )
        values.append([obj["columns"][arm] for arm in ("left", "right")])
    packed = np.asarray(values, dtype=np.uint32)
    require(packed.shape == (1536, 2, 7) and packed.max() < 65536, "circuit pool extent")
    return packed


def sequences(seed, population):
    """Keep the otherwise unused cyclic-shift allocation in the measurement stream."""
    x = np.random.default_rng(934503 + seed)
    y = np.random.default_rng(394317 + seed)
    for step in range(384):
        h = 3 + step % 2
        index = x.integers(1536, size=48)
        packed = population[index].reshape(96, 7)
        truth = x.integers(16, size=48, dtype=np.uint32).repeat(2)
        gum = x.gumbel(size=(h, 96, 7)).astype(np.float32)
        shift = (INDEX[np.arange(96) ^ 1] + 2 * x.integers(1, 48)) % 96
        logistic = y.logistic(size=(96, 16))
        choice = y.gumbel(size=(96, 9))
        yield index, packed, truth, gum, shift, logistic, choice


def event_bytes(*values):
    """Serialize contiguous arrays in their original field order."""
    return b"".join(a.tobytes(order="C") for a in values)


def log_derivative(logits, noise):
    selected = np.argmax(logits + noise, axis=1)
    z = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    delta = -z / z.sum(1, keepdims=True)
    delta[INDEX, selected] += 1.0
    return selected, delta


def batch(w, aligned, packed, truth, gum, coins, last):
    # 96 independent histories. A column's action is chosen before accessing
    # the row-specific reading. The derivative of a soft split is a covariance.
    table = ((packed[:, None, :] >> IDS[:, None]) & 1).astype(float)
    mismatch = np.zeros((96, 16), dtype=np.int8)
    asked = np.zeros((96, 7), dtype=bool)
    record = np.full((96, 4), 255, np.uint8)
    grad = np.zeros((96, 22))
    for i, eps in enumerate(gum):
        start = 2 * (len(gum) - i)
        coeff = w[start : start + 2]
        attention = np.exp(mismatch[:, :, None] * w[:2])
        attention /= attention.sum(1, keepdims=True)
        head = attention.transpose(0, 2, 1)
        p = head @ table
        balance = 4 * (p - p * p)
        logits = coeff @ balance
        logits[asked] = -np.inf
        j, delta = log_derivative(logits, eps)
        grad[:, start : start + 2] += np.einsum("bak,bk->ba", balance, delta)
        dmass = (head * mismatch[:, None, :]) @ table - p * (head @ mismatch[:, :, None])
        grad[:, :2] += 4 * coeff * np.einsum("bak,bk->ba", (1 - 2 * p) * dmass, delta)
        asked[INDEX, j] = True
        seen = table[INDEX, :, j]
        bit = seen[INDEX, truth]
        mismatch += seen != bit[:, None]
        record[:, i] = j + 128 * bit

    # Draw once using the first occurrence of each mismatch count. A missing
    # group has zero derivative, even though the same logit exists in memory.
    by_count = mismatch[:, None, :] == GROUPS
    first = by_count.argmax(-1)
    draw = coins[INDEX[:, None], first] + w[10:15] >= 0
    selected = draw[INDEX[:, None], mismatch]
    grad[:, 10:15] = by_count.any(-1) * (draw - 1 / (1 + np.exp(-w[10:15])))

    # Features are defined on the *proposed* set. The coordinate change
    # corresponds to a shift and rescaling of two explanatory variables.
    votes = selected @ POWERS
    support = selected.sum(1)
    count1 = np.einsum("bij,bi->bj", table, selected)
    minority = np.minimum(count1, support[:, None] - count1)
    inverse = 1 / np.maximum(1, support)
    if aligned:
        inverse = 4 * inverse - 3
        minority = 8 * minority - 4
    features = np.zeros((96, 9, 7))
    features[:, 0, 0] = features[:, 1, 2] = features[:, 2:, 4] = 1
    features[:, 0, 1] = features[:, 1, 3] = inverse
    features[:, 2:, 5] = inverse[:, None]
    features[:, 2:, 6] = minority
    claim, dv = log_derivative(features @ w[15:], last)
    grad[:, 15:] = np.einsum("bvk,bv->bk", features, dv)

    # Work with whole binary response words and bitwise projections for the
    # verifier. Neither the sampled proposal nor mismatch drives the truth.
    patterns = table.astype(np.uint8) @ (2 ** np.arange(7, dtype=np.uint8))
    bought = asked.astype(np.uint8) @ (2 ** np.arange(7, dtype=np.uint8))
    differences = patterns ^ patterns[INDEX, truth, None]
    live = (differences & bought[:, None]) == 0
    require(np.array_equal(live, mismatch == 0), "transcript support")
    evidence = np.all((differences == 0) | ~live, axis=1)
    witnessed = np.bitwise_or.reduce(np.where(live, differences, 0), axis=1)
    kind = np.where(live.sum(1) == 1, 0, 1)
    open_ok = (claim >= 2) & (((witnessed >> np.maximum(0, claim - 2)) & 1) == 1)
    ok = np.where(evidence, claim == kind, open_ok) & (live == selected).all(1)
    reward = np.where(ok, evidence, -1).astype(np.int8)
    result = dict(
        purchase=record,
        masks=votes.astype(np.uint16),
        claims=claim.astype(np.uint8),
        reward=reward,
        available=evidence.astype(np.int8),
    )
    return result, grad


def weights_for(assignment, r, a):
    report = 1.0 + r
    # Work in pairs by explicitly reversing the two sequence positions.
    peer = a[INDEX ^ 1]
    if assignment == "signed":
        return report, report
    if assignment == "evidence":
        return a.astype(float), report
    term = report / 32
    if assignment == "paired":
        term += a - peer
    elif assignment == "peer":
        term += peer
    else:
        require(assignment == "priority", "unrecognized acquisition multiplier")
        term += a
    return term, report


def moment_step(state, moments, index, score, a, v):
    # Adam ascent. The learned parameter blocks use separate score multipliers
    # but share the global norm cap and bias-correction clock.
    derivative = np.r_[a @ score[:, :10], v @ score[:, 10:]] / 96
    norm = np.linalg.norm(derivative)
    derivative /= max(1.0, norm + 1e-6)
    m, s = moments
    m += 0.1 * (derivative - m)
    s += 0.001 * (derivative * derivative - s)
    change = (m / (1 - 0.9**index)) / (np.sqrt(s / (1 - 0.999**index)) + 1e-8)
    state += 0.06 * change
    return int(norm + 1e-6 > 1.0)


def benchmark(seed, coordinate, pins):
    base = JOINT / "evidence"
    if coordinate == "basis":
        base = base / "basis"
    log = base / "training" / f"{coordinate}-{seed}.json"
    packed = log.with_suffix(".npz")
    for f in [log, packed]:
        require(
            digest(f) == pins[f.relative_to(ROOT).as_posix()], f"joint control changed for {seed}"
        )
    earlier = json.loads(log.read_text())
    training = arrays(packed, {k: v for k, v in SPEC.items() if k != "available"})
    return earlier, training


def verify_run(folder, seed, name, population, earlier, control):
    coordinate, assignment = name.split("-")
    path = folder / "training" / f"{name}-{seed}.json"
    checkpoint = json.loads(path.read_text())
    check_log(checkpoint, name, seed)
    require(digest(path.with_suffix(".npz")) == checkpoint["archive"], "training data identity")
    trace = arrays(path.with_suffix(".npz"), SPEC)
    require(
        checkpoint["initial"] == earlier["initial"], "starting point differs from pinned control"
    )
    w = vector(earlier["initial"])
    require(not w[10:].any(), "reporter initialization")
    m = np.zeros((2, 22))
    reference = {item["step"]: item for item in checkpoint["progress"]}
    prior = {item["step"]: item for item in earlier["progress"]}
    if assignment == "signed":
        require(earlier["weights"] == checkpoint["weights"], "signed control weights diverged")
        for k, x in control.items():
            require(np.array_equal(trace[k], x), f"signed control {k} differs")
    base_stream, full_stream, actions, feedback = (sha256() for _ in range(4))
    clipped = 0
    peak = 0.0
    for j, values in enumerate(sequences(seed, population)):
        panels, packed, truth, gum, shift, coins, last = values
        step = j + 1
        require(
            np.array_equal(trace["systems"][j], panels)
            and np.array_equal(trace["truth"][j], truth[::2]),
            f"schedule mismatch at step {step}",
        )
        primary = event_bytes(panels, truth, gum, shift)
        base_stream.update(primary)
        full_stream.update(primary + event_bytes(packed, coins, last))
        raw, g = batch(w, coordinate == "basis", packed, truth, gum, coins, last)
        for k, x in raw.items():
            require(np.array_equal(trace[k][j], x), f"{name}/{seed} {k} at step {step}")
        actions.update(event_bytes(*(raw[k] for k in ("purchase", "claims", "masks", "reward"))))
        a, v = weights_for(assignment, raw["reward"], raw["available"])
        feedback.update(event_bytes(raw["available"], a, v))
        clipped += moment_step(w, m, step, g, a, v)
        if step not in reference:
            continue
        entry = reference[step]
        old = prior[step]
        require(
            full_stream.hexdigest() == entry["draws"] == old["draws"]
            and base_stream.hexdigest() == entry["base_draws"] == old["base_draws"],
            "draw hash",
        )
        require(
            entry["feedback"] == feedback.hexdigest() and entry["trace"] == actions.hexdigest(),
            "action or feedback digest",
        )
        rewards = trace["reward"][:step]
        require(
            (
                entry["episodes"],
                entry["reward_total"],
                entry["positives"],
                entry["valid"],
                entry["available"],
            )
            == (
                step * 96,
                int(rewards.sum()),
                int((rewards == 1).sum()),
                int((rewards >= 0).sum()),
                int(trace["available"][:step].sum()),
            ),
            "progress totals",
        )
        if assignment == "signed":
            require(
                entry["parameters"] == old["parameters"] and entry["trace"] == old["trace"],
                "signed control window mismatch",
            )
        coordinates = np.asarray(entry["coordinates"])
        require(coordinates.shape == (7,) and np.isfinite(coordinates).all(), "coordinate support")
        expected = vector(entry["parameters"])
        actual = convert(w) if coordinate == "basis" else w
        deviation = max(np.max(np.abs(expected - actual)), np.max(np.abs(w[15:] - coordinates)))
        require(
            deviation < LIMIT, f"optimizer drift of {deviation} at step {step} for {name}/{seed}"
        )
        peak = max(peak, float(deviation))
    return dict(
        seed=seed,
        mode=name,
        steps=384,
        trials=384 * 96,
        logged=len(WINDOWS),
        signed_control=assignment == "signed",
        clip_count=clipped,
        archive=checkpoint["archive"],
        checkpoint=digest(path),
        draws=full_stream.hexdigest(),
        feedback=feedback.hexdigest(),
        available=int(trace["available"].sum()),
        valid=int((trace["reward"] >= 0).sum()),
        certified=int((trace["reward"] == 1).sum()),
        peak=peak,
    )


def evidence_control(folder):
    """Inspect the pure evidence treatment, where both selectors use multiplier A."""
    count = available = 0
    for seed in SEEDS:
        paths = [folder / "training" / f"{base}-evidence-{seed}.json" for base in BASES]
        left, right = [json.loads(p.read_text()) for p in paths]
        for x, y in zip(left["progress"], right["progress"], strict=True):
            require(
                all(x["parameters"][k] == y["parameters"][k] for k in ("temperatures", "scales")),
                "different evidence selectors",
            )
        a, b = [arrays(p.with_suffix(".npz"), SPEC) for p in paths]
        require(
            all(np.array_equal(a[k], b[k]) for k in ("purchase", "available", "systems", "truth")),
            "measurement mismatch in the evidence control",
        )
        count += a["available"].size
        available += int(a["available"].sum())
    return dict(
        seeds=len(SEEDS),
        paired_trials=count,
        identical_selector_snapshots=len(SEEDS) * len(WINDOWS),
        common_conclusive=available,
    )


def exposure(folder, runs):
    """Quantify shared pair assignments once per seed, after schedule checks."""
    summary = []
    across = np.zeros((2, 1536, 16), dtype=np.int32)
    for r in runs:
        if r["mode"] != "count-signed":
            continue
        p = folder / "training" / f"count-signed-{r['seed']}.npz"
        require(digest(p) == r["archive"], "assignment archive changed")
        trace = arrays(p, SPEC)
        tally = np.zeros_like(across)
        for k in (0, 1):
            np.add.at(tally[k], (trace["systems"][k::2], trace["truth"][k::2]), 1)
        require(tally.sum() == 384 * 48, "pair count")
        across += tally
        counts = tally.sum((0, 2))
        summary.append(
            dict(
                seed=r["seed"],
                systems_seen=int(np.count_nonzero(counts)),
                least_pairs=int(counts.min()),
                most_pairs=int(counts.max()),
                distinct_system_rows=int(np.count_nonzero(tally.sum(0))),
                distinct_system_row_budgets=int(np.count_nonzero(tally)),
                systems_by_budget=[int(np.count_nonzero(a.sum(1))) for a in tally],
            )
        )
    require(
        len(summary) == len(SEEDS) and np.all(across.sum((0, 2)) > 0), "unseen training systems"
    )
    return dict(
        per_seed=summary,
        shared_pair_draws=int(across.sum()),
        distinct_system_rows=int(np.count_nonzero(across.sum(0))),
        distinct_system_row_budgets=int(np.count_nonzero(across)),
    )


def run(folder, seeds=SEEDS):
    pins = get_pins()
    population = pool()
    rows = []
    for seed in seeds:
        baseline = {name: benchmark(seed, name, pins) for name in BASES}
        require(
            baseline["basis"][0]["initial"] == baseline["count"][0]["initial"],
            "initial parameters disagree",
        )
        for name in VARIANTS:
            output = verify_run(folder, seed, name, population, *baseline[name.split("-")[0]])
            print(seed, name, "maximum coefficient error", output["peak"], flush=True)
            rows.append(output)
    return rows


if __name__ == "__main__":
    import argparse
    from .common import SOURCE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=str, nargs="?", default=SOURCE)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    parser.add_argument("--write", type=str)
    opts = parser.parse_args()
    from pathlib import Path

    summary = run(Path(opts.folder), opts.seeds or SEEDS)
    print(len(summary), "models;", sum(x["trials"] for x in summary), "trials")
    if opts.write:
        with Path(opts.write).open("x") as target:
            json.dump(summary, target, indent=2, allow_nan=False)
            target.write("\n")
