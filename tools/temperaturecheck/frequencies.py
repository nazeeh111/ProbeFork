"""Secondary frequency-standardization replay, separate from the primary estimator."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

from .crossed import AXES, weights
from .records import BASE, POLICIES, ROOT, Inputs, check
from .scores import GRID, Scores, outcomes, pool, summarize

DESIGN = "experiments/temperature/FREQUENCIES.md"
PIN = "a1083674d143b02b6519115629391df51f227920ee863e873f6e91a7ef4b8f10"
METHODS = POLICIES[:3]


def class_weights(counts):
    """Axes are sample, acquisition, stratum, correct verdict."""
    unsupported = (counts == 0).any(axis=1)
    # The policies have equal stratum sizes. Pool counts, restrict, then normalize.
    pooled = np.where(unsupported, 0.0, counts.sum(axis=1))
    normalizer = pooled.sum(axis=-1, keepdims=True)
    check(normalizer > 0, "no common support for a stratum")
    common = pooled / normalizer
    factors = np.divide(
        common[:, None], counts, out=np.zeros_like(counts, dtype=np.float64), where=counts != 0
    )
    return common, factors / 4, unsupported


def conditional_sums(logits, labels):
    """Sum losses by system, budget–arm pair, true verdict and temperature."""
    scores = Scores(logits, labels)
    losses = np.stack([scores.losses(t, "nll") for t in GRID], axis=-1)
    indicator = np.eye(3)[labels.reshape(-1, 4, 16)]
    return indicator.swapaxes(-1, -2) @ losses.reshape(-1, 4, 16, len(GRID))


def standardize(logits, truth, panels):
    """Use all three acquisition policies to estimate a common mix in each resample."""
    n = truth.shape[1]
    labels = truth[:3].reshape(3, n, 4, 16)
    per_system = np.eye(3, dtype=np.uint8)[labels].sum(axis=-2, dtype=np.uint8).swapaxes(0, 1)
    totals = (panels @ per_system.reshape(n, -1).astype(np.float64)).reshape(-1, 3, 4, 3)
    mix, factors, dropped = class_weights(totals)
    # Last axis 0 is unadjusted, 1 is standardized. Row zero is the full sample.
    choice = np.empty((len(panels), 3, 2), dtype=np.uint8)
    min_gap = np.full((3, 2), np.inf)
    ties = np.zeros((3, 2), dtype=np.int64)
    for p in range(3):
        table = conditional_sums(logits[p], truth[p]).reshape(n, -1)
        for start in range(0, len(panels), 1024):
            block = slice(start, start + 1024)
            grouped = (panels[block] @ table).reshape(-1, 4, 3, len(GRID))
            adjusted = np.einsum("bkv,bkvt->bt", factors[block, p], grouped)
            plain = grouped.sum(axis=(1, 2)) / (n * 64)
            for mode, loss in enumerate((plain, adjusted)):
                winner = np.argmin(loss, axis=-1)
                choice[block, p, mode] = winner
                t = np.arange(len(loss))
                first = loss[t, winner]
                loss[t, winner] = np.inf
                gap = loss.min(axis=1) - first
                ties[p, mode] += np.count_nonzero(gap == 0)
                min_gap[p, mode] = min(min_gap[p, mode], gap.min())
    details = {
        "counts": totals[0].astype(int).tolist(),
        "weights": mix[0].tolist(),
        "minimum_gap": min_gap.tolist(),
        "tie_count": ties.tolist(),
        "point_dropped": dropped[0].tolist(),
        "resamples_dropped": dropped[1:].sum(axis=0).tolist(),
    }
    return choice, per_system, dropped, details


def score(calibration, target, seeds, axes):
    reader, source, _, test = (np.vstack([np.ones(x.shape[1]), x]) for x in axes)
    rows = {f"standard/{p}": [] for p in METHODS}
    rows["fixed_2"] = []
    estimates = np.zeros((len(reader), 3, 2))
    samples, counts, dropped, by_seed = [], [], [], []
    for s, seed in enumerate(seeds):
        fitted, c, d, info = standardize(calibration.logits[:, s], calibration.truth[:, s], source)
        samples.append(fitted[1:])
        counts.append(c)
        dropped.append(d[1:])
        truth = target.truth[0, s]
        scores = Scores(target.logits[0, s], truth)
        grid, lookup = np.unique(fitted.ravel(), return_inverse=True)
        curve = scores.curve("brier", GRID[grid])
        risk = (test @ curve) / test.shape[1]
        selected = risk[np.arange(len(test))[:, None, None], lookup.reshape(fitted.shape)]
        estimates += selected * reader[:, s, None, None]
        gap = selected[0, 1] - selected[0, 2]
        by_seed.append(
            {
                "seed": seed,
                "grid_indices": fitted[0].tolist(),
                "scales": GRID[fitted[0]].tolist(),
                "brier": selected[0].tolist(),
                "gaps": gap.tolist(),
                "change": float(gap[1] - gap[0]),
                **info,
            }
        )
        events = outcomes(truth, scores.pred, target.exact[0, s], target.accepted[0, s])
        for name, temp in zip(rows, [*GRID[fitted[0, :, 1]], 2.0], strict=True):
            row = summarize(scores, events, target.spent[0, s], temp)
            rows[name].append({"seed": seed, **row})
    estimates /= len(seeds)
    for i, group in enumerate(rows.values()):
        pooled = pool(group)
        if i < 3:
            check(abs(pooled["brier"] - estimates[0, i, 1]) < 2e-13, "standardized score drift")
        group.append({"seed": None, **pooled})
    gaps = estimates[:, 1] - estimates[:, 2]
    delta = gaps[:, 1] - gaps[:, 0]
    limits = np.quantile(delta[1:], [0.025, 0.975], method="linear")
    receipt = {
        "by_seed": by_seed,
        "policies": METHODS,
        "metrics": rows,
        "brier": estimates[0].tolist(),
        "gaps": gaps[0].tolist(),
        "change": float(delta[0]),
        "interval": limits.tolist(),
    }
    outputs = {
        "counts": np.stack(counts),
        "choices": np.stack(samples, axis=1),
        "dropped": np.stack(dropped, axis=1),
        "brier": estimates[1:],
        "gaps": gaps[1:],
        "change": delta[1:],
    }
    return receipt, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work/scale-ref26/frequencies")
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    inputs.read(DESIGN)
    check(inputs.digests[DESIGN] == PIN, "secondary protocol drift")
    calibration = inputs.archive("fit_circuit")
    target = inputs.archive("optics")
    sizes = [len(inputs.seeds)] + [inputs.cohorts[k]["count"] for k in AXES[1:]]
    with np.load(io.BytesIO(inputs.read(f"{BASE}/bootstrap.npz")), allow_pickle=False) as z:
        receipt, output = score(calibration, target, inputs.seeds, weights(z, sizes))
    out.mkdir(parents=True, exist_ok=False)
    samples = out / "samples.npz"
    with samples.open("xb") as stream:
        np.savez_compressed(stream, **output)
    with np.load(samples, allow_pickle=False) as z:
        check(all(np.array_equal(z[k], v) for k, v in output.items()), "sample write failed")
    receipt["inputs"] = inputs.digests
    receipt["code"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(__file__).parent.glob("*.py")
    }
    receipt["samples"] = hashlib.sha256(samples.read_bytes()).hexdigest()
    record = out / "frequencies.json"
    with record.open("x", encoding="utf-8") as stream:
        print(json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2), file=stream)
    check(json.loads(record.read_bytes()) == json.loads(json.dumps(receipt)), "record write failed")


if __name__ == "__main__":
    main()
