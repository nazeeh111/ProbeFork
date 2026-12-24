"""Check correspondence outcomes from projected words and exact integer counts.

This checker uses no simulator, optimizer, production statistics or audit code.
Run with python -BI tools/studychecks/joint_paths.py from the repository root.
"""

import csv
import gzip
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

BASE = Path("results/correspondence")
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
AGENTS = ("initial", "own", "aligned", "shuffled", "averaged")
CLASSICAL = ("entropy", "classes", "ec2", "rollout", "oracle", "fixed")
ROSTER = [
    *CLASSICAL,
    *(f"random:{i}" for i in range(8)),
    *(f"{v}:{s}" for s in SEEDS for v in AGENTS),
]
LABELS = ("3", "4", "both")


def table(name, columns):
    with (BASE / "tables" / f"{name}.csv").open() as f:
        records = list(csv.DictReader(f))
    result = {tuple(row[x] for x in columns): row for row in records}
    assert len(result) == len(records)
    return result


def read_side(name, rows, side, horizon):
    # For each menu, precompute all 128 possible projections of its 16 response words.
    n = len(rows)
    c = np.asarray([r["columns"][side] for r in rows], dtype=np.uint32)
    words = sum(((x[:, None] >> np.arange(16)) & 1) << i for i, x in enumerate(c.T))
    visible = words[:, None, :] & np.arange(128)[None, :, None]
    match = visible[..., None] == visible[:, :, None, :]
    classes = match @ (1 << np.arange(16, dtype=np.uint32))
    assert classes.shape == (n, 128, 16)
    del match
    path = BASE / "paths" / f"{name}-{horizon}-{side}.npz"
    with np.load(path, allow_pickle=False) as src:
        assert src["names"].tolist() == ROSTER
        assert np.array_equal(c, src["columns"])
        assert np.array_equal(classes[:, -1], src["cell"])
        full = classes[:, -1]
        traces = src["traces"]
        assert traces.shape == (len(ROSTER), n, 16, horizon)
        chosen = np.zeros(traces.shape[:3], np.uint8)
        stopped = np.zeros_like(chosen, bool)
        current = np.full_like(chosen, 65535, dtype=np.uint32)
        for step in range(horizon):
            test = traces[..., step]
            assert ((test >= -1) & (test < 7)).all()
            active = test != -1
            assert not (active & stopped).any()
            # Every other candidate still possible for a row must give the same next action.
            for row in range(16):
                equal_actions = test == test[:, :, row, None]
                assert not ((((current >> row) & 1) == 1) & ~equal_actions).any()
            stopped |= ~active
            chosen |= (np.left_shift(1, np.maximum(test, 0)) * active).astype(np.uint8)
            after = classes[np.arange(n)[:, None], chosen, np.arange(16)]
            assert np.array_equal(after < current, active)
            current = after
        assert np.array_equal(src["live"], current)
        return current == full, np.bitwise_count(chosen), np.bitwise_count(full)


def exact_interval(counts, primary):
    # Draw paired seeds and systems then directly sum each sampled rectangle.
    # Linear percentile interpolation uses exact rational ranks on integer totals.
    n_seeds, n_systems = counts.shape
    assert n_seeds == 12 and n_systems in (320, 128)
    generator = np.random.Generator(np.random.PCG64(81281))
    seeds = generator.integers(12, size=(10000, 12))
    systems = generator.integers(n_systems, size=(10000, n_systems))
    totals = np.empty(10000, np.int64)
    for i in range(0, 10000, 125):
        batch = slice(i, i + 125)
        totals[batch] = counts[seeds[batch, :, None], systems[batch, None, :]].sum((1, 2))
    totals.sort()
    denominator = 12 * n_systems * 32
    tail = 80 if primary else 40

    def percentile(k):
        quot, rem = divmod(k * 9999, tail)
        numerator = int(totals[quot]) * (tail - rem) + int(totals[quot + 1]) * rem
        return Fraction(numerator, denominator * tail)

    values = (Fraction(int(counts.sum()), denominator), percentile(1), percentile(tail - 1))
    return {
        "diff": float(values[0]),
        "lo": float(values[1]),
        "hi": float(values[2]),
        "exact": list(map(str, values)),
        "positive": int((counts.sum(1) > 0).sum()),
        "negative": int((counts.sum(1) < 0).sum()),
    }


def audit(name, n, scores, contrasts):
    with gzip.open(BASE / "data" / f"{name}.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == n
    data = []
    count = purchases = 0
    for horizon in (3, 4):
        a, x, k = read_side(name, rows, "left", horizon)
        b, y, j = read_side(name, rows, "right", horizon)
        assert np.array_equal(k, j)
        count += a.size + b.size
        purchases += int(x.sum() + y.sum())
        joint = a & b
        d = dict(
            both=joint.sum(-1),
            either=(a | b).sum(-1),
            marginal=a.sum(-1) + b.sum(-1),
            tests=x.sum(-1) + y.sum(-1),
            identified=(joint & (k == 1)).sum(-1),
            ambiguous=(joint & (k > 1)).sum(-1),
            independent=a.sum(-1) * b.sum(-1),
        )
        d["covariance"] = 16 * d["both"] - d["independent"]
        data.append(d)
    units = dict(
        both=16,
        either=16,
        marginal=32,
        tests=32,
        identified=16,
        ambiguous=16,
        independent=256,
        covariance=256,
    )
    data.append({key: data[0][key] + data[1][key] for key in units})
    max_gap = 0
    for budget, raw in zip(LABELS, data, strict=True):
        for pos, model in enumerate(ROSTER):
            row = scores[name, budget, model]
            assert int(row["systems"]) == n
            for key, denominator in units.items():
                target = int(raw[key][pos].sum()) / (
                    n * denominator * (2 if budget == "both" else 1)
                )
                max_gap = max(max_gap, abs(target - float(row[key])))
    assert max_gap < 1e-14
    actual = data[-1]["both"]
    groups = {m: actual[[ROSTER.index(f"{m}:{s}") for s in SEEDS]] for m in AGENTS}
    by_policy = {m: float(v.mean() / 32) for m, v in groups.items()}
    by_policy.update({m: float(actual[ROSTER.index(m)].mean() / 32) for m in CLASSICAL})
    paired = {}
    for other in ("shuffled", "own", "averaged"):
        delta = groups["aligned"] - groups[other]
        primary = name == "aperture" and other != "averaged"
        stats = exact_interval(delta, primary)
        reported = contrasts[name, "both", "aligned", other, "both"]
        assert int(reported["primary"]) == primary
        assert float(reported["level"]) == (0.975 if primary else 0.95)
        assert all(
            abs(float(reported[key]) - stats[key]) < 1e-14
            for key in ("diff", "lo", "hi", "negative", "positive")
        )
        by_seed = [float(x) for x in reported["by_seed"].split()]
        assert np.array_equal(by_seed, delta.sum(1) / (n * 32))
        paired[other] = stats
    return dict(
        episodes=count,
        measurements=purchases,
        seedwise_rows=len(ROSTER) * 3,
        maximum_error=max_gap,
        joint=by_policy,
        aligned_minus=paired,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    scores = table("seedwise", ("cohort", "budget", "method"))
    contrasts = table("contrasts", ("cohort", "budget", "policy", "control", "metric"))
    check = {
        name: audit(name, n, scores, contrasts) for name, n in [("aperture", 320), ("signed", 128)]
    }
    check["program"] = sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(check, indent=2, allow_nan=False))
