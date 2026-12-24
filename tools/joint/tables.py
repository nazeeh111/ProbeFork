"""Reproduce rates and conditional crossed bootstrap intervals from released paths."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from .signals import csv_text
from .study import BUDGETS, DEPLOY, EVALUATE, SEEDS, arrays, emit, panels, require


def check_trace(raw, cols, n, seed, *, methods=DEPLOY):
    """Rederive who survives, using bitsets, and reject hidden-information policies."""
    p = len(methods)
    systems, arms, m = cols.shape
    size = (p, systems, arms, 2, n)
    specification = {
        "purchase": ((*size, 4), np.uint8),
        "masks": (size, np.uint32),
        "claims": (size, np.uint8),
        "reward": (size, np.int8),
    }
    require(
        set(raw) == set(specification) | {"names", "seed"}
        and tuple(raw["names"]) == methods
        and raw["seed"].shape == ()
        and raw["seed"] == seed,
        "incompatible evidence archive",
    )
    for key, (dims, t) in specification.items():
        require(raw[key].shape == dims and raw[key].dtype == t, "unexpected shape or dtype")
    full = np.uint32((1 << n) - 1)
    require(raw["claims"].max() < m + 2 and raw["masks"].max() <= full, "invalid claim encoding")
    i = np.arange(systems)[:, None, None]
    side = np.arange(arms)[:, None]
    hidden = np.arange(n, dtype=np.uint32)

    def uniform(x, a):
        # Candidates in one observed history must act identically.
        representative = np.frexp(a & (0 - a))[1] - 1
        require(
            np.array_equal(x, np.take_along_axis(x, representative, axis=-1)),
            "policy depends on private evidence",
        )

    common = np.full((systems, arms, n), full, np.uint32)
    for column in cols.transpose(2, 0, 1):
        values = column[:, :, None]
        common &= np.where((values >> hidden) & 1, values, full ^ values)
    reached = np.full(size, full, np.uint32)
    for b, h in enumerate(BUDGETS):
        seq = raw["purchase"][:, :, :, b]
        require((seq[:, :, :, :, h:] == 255).all(), "nonempty padding")
        seen = np.zeros(seq.shape[:-1], np.uint32)
        live = reached[:, :, :, b]
        for entry in seq[:, :, :, :, :h].transpose(4, 0, 1, 2, 3):
            action = entry & 127
            observed = entry >> 7
            require(action.max() < m, "invalid query")
            uniform(action, live)
            bit = np.uint32(1) << action.astype(np.uint32)
            require(not np.any(seen & bit), "repeated query")
            seen |= bit
            values = cols[i, side, action]
            require(np.array_equal((values >> hidden) & 1, observed), "wrong measurement")
            live &= np.where(observed, values, full ^ values)
        uniform(raw["masks"][:, :, :, b], live)
        uniform(raw["claims"][:, :, :, b], live)

    response = raw["claims"]
    ready = reached == common[None, :, :, None, :]
    unique = np.bitwise_count(reached) == 1
    correct = raw["masks"] == reached
    j = np.maximum(response, 2) - 2
    witness = cols[i[..., None], side[..., None], j]
    a = witness & reached
    positive = response < 2
    good_positive = correct & ready & (response == np.where(unique, 0, 1))
    good_open = correct & ~positive & (a > 0) & (a < reached)
    valid = good_positive | good_open
    r = np.where(valid, positive.astype(np.int8), -1)
    require(np.array_equal(r, raw["reward"]), "altered grading")
    return dict(
        certified=good_positive,
        identified=good_positive & unique,
        ambiguous=good_positive & ~unique,
        unresolved=good_open,
        valid=valid,
        reward=r,
        exact_set=correct,
        available=ready,
        unsupported=positive & ~valid,
        unsupported_unique=(response == 0) & ~valid,
        wrong_set_claim=positive & ~correct,
        invalid_refusal=~positive & ~valid,
        missed=ready & ~good_positive,
    )


@lru_cache(maxsize=1)
def resamples(seeds, systems):
    rng = np.random.default_rng(81281)

    def samples(n):
        indices = rng.integers(n, size=(10000, n))
        bins = np.bincount((indices + np.arange(10000)[:, None] * n).ravel(), minlength=n * 10000)
        return bins.reshape(10000, n).astype(float)

    return samples(seeds), samples(systems)


def bounds(values):
    a, b = resamples(*values.shape)
    estimates = np.einsum("ij,ij->i", a @ values, b) / values.size
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def seeds_for(folder, name, seed_list):
    n, cols = panels(name)
    rates = []
    for seed in seed_list:
        raw = arrays(folder / "evaluation" / f"{name}-{seed}.npz")
        metrics = check_trace(raw, cols, n, seed)
        rates.append({k: x.mean(axis=(2, 4)) for k, x in metrics.items()})
    return n, {k: np.stack([r[k] for r in rates], axis=0) for k in rates[0]}


def tables(folder):
    observations = []
    overall = []
    contrasts = []
    for name in EVALUATE:
        n, rates = seeds_for(folder, name, SEEDS)
        # Axes are matched seed, method, apparatus, budget after averaging
        # over both arms and all truths of each system.
        systems = rates["valid"].shape[2]
        for label in ("avg", 3, 4):
            scores = {
                k: (x.mean(-1) if label == "avg" else x[..., label - 3]) for k, x in rates.items()
            }
            for i, policy in enumerate(DEPLOY):
                episodes = systems * n * 2 * (2 if label == "avg" else 1)
                base = dict(cohort=name, budget=label, policy=policy)
                for j, seed in enumerate(SEEDS):
                    observations.append(
                        dict(
                            **base,
                            seed=seed,
                            episodes=episodes,
                            **{k: float(v[j, i].mean()) for k, v in scores.items()},
                        )
                    )
                overall.append(
                    dict(
                        **base,
                        systems=systems,
                        seeds=len(SEEDS),
                        episodes=episodes * len(SEEDS),
                        **{k: float(v[:, i].mean()) for k, v in scores.items()},
                    )
                )
            if label == "avg":
                for k in ("certified", "available", "valid", "reward", "exact_set", "unsupported"):
                    count = scores[k][:, 0]
                    for i, other in enumerate(DEPLOY):
                        diff = count if i == 0 else count - scores[k][:, i]
                        lo, hi = bounds(diff)
                        contrasts.append(
                            dict(
                                cohort=name,
                                metric=k,
                                target="count",
                                subtract="none" if i == 0 else other,
                                estimate=float(diff.mean()),
                                lo=lo,
                                hi=hi,
                                positive_seeds=int((diff.mean(-1) > 0).sum()),
                                seeds=len(SEEDS),
                                systems=systems,
                            )
                        )
        print(
            "Reconstructed",
            name,
            sum(r["episodes"] for r in overall if r["cohort"] == name and r["budget"] == "avg"),
            "trajectories",
            flush=True,
        )
    emit(folder / "seedwise.csv", csv_text(observations))
    emit(folder / "rates.csv", csv_text(overall))
    emit(folder / "estimates.csv", csv_text(contrasts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    tables(p.parse_args().folder)
