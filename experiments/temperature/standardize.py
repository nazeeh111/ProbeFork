"""Secondary effect of standardizing the source verdict mix before fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.merge import load
from .analyze import (briers, estimates, frequencies, indices, read, refit, summary,
                      table, DRAWS)
from .collect import verify_lock, write
from .data import HERE, POLICIES, SEEDS, require, save_json, sha
from .metrics import GRID, evaluate


def strata(z, y):
    """Rows are systems, strata are the four (budget,arm) combinations."""
    labels = y.reshape(len(y), 4, 16)
    mask = np.eye(3)[labels]
    counts = mask.sum(2)
    z = z.reshape(len(y), 4, 16, 3).astype(float)
    z -= z.max(-1, keepdims=True)
    target = np.take_along_axis(z, labels[..., None], axis=-1)[..., 0]
    values = []
    for t in GRID:
        loss = np.log(np.exp(z/t).sum(-1))-target/t
        values.append(np.einsum("ijk,ijkc->ijc", loss, mask))
    return counts, np.stack(values, axis=-1)


def fit_mix(counts, loss, weights, *, chunk=1000):
    """Fit three scales within one model seed, keeping acquisition and strata paired.

    counts [system,policy,stratum,category] stores totals over the sixteen names.
    loss adds a final temperature axis. A weight is the number of occurrences
    of the system in a draw of the calibration population.
    """
    selected = []
    excluded = 0
    require(weights.ndim == 2 and weights.shape[1] == len(counts)
            and np.all(weights >= 0) and np.all(weights.sum(1) == len(counts)), "weights")
    for i in range(0, len(weights), chunk):
        w = weights[i:i+chunk]
        cells = (w @ counts.reshape(len(counts), -1)).reshape(len(w), *counts.shape[1:])
        common = (cells > 0).all(axis=1, keepdims=True)
        excluded += int((~common).sum())
        mix = cells.mean(axis=1, keepdims=True)*common
        total = mix.sum(-1, keepdims=True)
        require(np.all(total > 0), "no shared verdict category")
        mix /= total
        # E_{stratum, class ~ mix} E[loss | class, stratum].
        factor = mix/np.maximum(1., cells)
        values = (w @ loss.reshape(len(loss), -1)).reshape(len(w), *loss.shape[1:])
        risk = np.einsum("rpsc,rpscg->rpg", factor, values)/cells.shape[2]
        selected.append(risk.argmin(axis=-1))
    return np.concatenate(selected), excluded


def select(data, weights, nll):
    """Fit within each reader independently of its frequency in the seed draw."""
    support, decisions, excluded = [], [], []
    for i in range(len(SEEDS)):
        records = [strata(z, y) for z, y in zip(data["logits"][:3, i], data["truth"][:3, i],
                                               strict=True)]
        counts = np.stack([a for a, b in records], axis=1)
        losses = np.stack([b for a, b in records], axis=1)
        require(np.allclose(losses.sum((2, 3))/64, nll[:3, i].transpose(1, 0, 2),
                            rtol=1e-12, atol=1e-12), "different policy risks")
        choice, missing = fit_mix(counts, losses, weights)
        support.append(counts.astype(np.uint8))
        decisions.append(choice.astype(np.uint8))
        excluded.append(missing)
        print("fit common verdict frequencies for reader", SEEDS[i], flush=True)
    return np.stack(support), np.stack(decisions, axis=2), np.asarray(excluded)


def scores(losses, source_indices, target_weights, seed_weights, chunk=400):
    """For a given scale index per replicate, policy and seed, average target Brier."""
    blocks = []
    for i in range(0, len(source_indices), chunk):
        sl = slice(i, i+chunk)
        risk = losses[np.arange(losses.shape[0]), source_indices[sl]]
        by_seed = np.einsum("rpsx,rx->rps", risk, target_weights[sl])/target_weights.shape[1]
        blocks.append((by_seed*seed_weights[sl, None]).mean(-1))
    return np.concatenate(blocks)


def draw_weights(folder):
    draws = load(folder/"bootstrap.npz")
    result = {}
    for k, block in indices(DRAWS).items():
        require(np.array_equal(block, draws[k]), "mismatched resamples", k)
        result[k] = frequencies(np.concatenate((np.arange(block.shape[1])[None], block)))
    return result


def compare(folder, check=False):
    lock, nll = verify_lock(folder)
    weights = draw_weights(folder)
    source = load(folder/"records/fit_circuit.npz")
    counts, fitted, excluded = select(source, weights["fit_circuit"], nll[0])
    raw = refit_all(nll[0, :3], weights["fit_circuit"])
    require(np.array_equal(GRID[raw[0]], lock["fitted"][0][:3]), "original scales")
    optical = read(folder, "optics")
    loss = briers({k: optical[k][:1] for k in ("truth", "logits")})[0]
    raw_risk, std_risk = [scores(loss, choices, weights["optics"], weights["seeds"])
                          for choices in (raw, fitted)]
    before = raw_risk[:, 1]-raw_risk[:, 2]
    after = std_risk[:, 1]-std_risk[:, 2]
    change = after-before
    interval = np.quantile(change[1:], [.025, .975], method="linear")
    print("Before, after, change and 95% interval", before[0], after[0], change[0], interval)
    by_seed = []
    per_policy = []
    for j, name in enumerate(POLICIES[:3]):
        for i, seed in enumerate(SEEDS):
            by_seed.append(dict(policy=name, seed=seed, original=GRID[raw[0, j, i]],
                                adjusted=GRID[fitted[0, j, i]],
                                original_brier=loss[i, raw[0, j, i]].mean(),
                                adjusted_brier=loss[i, fitted[0, j, i]].mean()))
        per_policy.append(("standardized_"+name, GRID[fitted[0, j]]))
    per_policy.extend(estimates(lock))
    per_policy.append(("fixed_two", np.full(len(SEEDS), 2.)))
    table_rows = []
    for name, t in per_policy:
        values = evaluate(optical["logits"][0], optical["truth"][0], t)
        row, _ = summary(dict(calibration=name), values, optical["truth"][0],
                         optical["accepted"][0], optical["spent"][0],
                         optical["live"][0] == optical["proposal"][0])
        table_rows.append(row)
    require(np.allclose([r["brier"] for r in table_rows[:3]], std_risk[0],
                        atol=1e-12, rtol=0), "inconsistent standardized Brier")
    write(folder/"standardized.npz", check, counts=counts, choices=fitted, unadjusted=raw,
          gaps=np.stack([before, after, change], axis=1), dropped=excluded)
    table(folder/"tables/standardized.csv", table_rows, check)
    table(folder/"tables/scales.csv", by_seed, check)
    products = ("standardized.npz", "tables/standardized.csv", "tables/scales.csv",
                "analysis.json", "bootstrap.npz", "scales.json", "records/optics.npz")
    record = dict(plan=sha(HERE/"FREQUENCIES.md"), script=sha(Path(__file__)),
                  draws=DRAWS, before=float(before[0]), after=float(after[0]),
                  change=float(change[0]), interval=interval.tolist(),
                  original_missing=int(((counts.sum(1) == 0).any(axis=1)).sum()),
                  missing_including_refits=int(excluded.sum()),
                  files={x: sha(folder/x) for x in products})
    save_json(folder/"standardized.json", record, check)


def refit_all(nll, weights, chunk=256):
    return np.concatenate([refit(nll, weights[i:i+chunk])
                           for i in range(0, len(weights), chunk)]).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.check)
