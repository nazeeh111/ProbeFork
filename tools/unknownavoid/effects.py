"""Conditional comparisons. Positive intervention effects favor banning the test."""

from fractions import Fraction as F
import numpy as np

from tools.unknownreplay import ACTORS, SEEDS, require
from tools.unknownreplay.statistics import quantile

from .classical import RULES


def describe(key, raw, rng):
    labels = raw["roster"].tolist()
    n = len(raw["ids"])
    rates = {}
    full, blocked = {}, {}
    for name in (*RULES, *ACTORS):
        idx = (
            [labels.index(name)] if name in RULES else [labels.index(f"{name}-{s}") for s in SEEDS]
        )
        a, b = raw["specimen"][:, idx]
        dx, dy = raw["spent"][:, idx]
        used = raw["used"][idx]
        newly = int((b & ~a).sum())
        lost = int((a & ~b).sum())
        require(newly - lost == int(b.sum()) - int(a.sum()), "paired identity")
        if name not in RULES:
            require(not ((a != b) & ~used).any(), "outside treated paths")
        rates[name] = dict(
            worlds=int(a.size),
            wins=int(a.sum()),
            ordinary_wins=int(b.sum()),
            gained=newly,
            lost=lost,
            used=int(used.sum()),
            charges=int(dx.sum()),
            ordinary_charges=int(dy.sum()),
        )
        full[name] = a.sum(2, dtype=np.int32)
        blocked[name] = b.sum(2, dtype=np.int32)
    # Use one set of paired crossed resamples per cohort, matching the original study.
    s, p = rng.draw(len(SEEDS)), rng.draw(n)
    weights = np.zeros((rng.size, len(SEEDS)), np.int32)
    np.add.at(weights, (np.arange(len(s))[:, None], s), 1)
    effects = {}

    def compare(label, diff):
        require(diff.shape == (24, n), "seed alignment")
        selected = np.einsum("ij,jk->ik", weights, diff, dtype=np.int32)
        totals = np.take_along_axis(selected, p, axis=1).sum(1)
        for i in (0, 7219, len(s) - 1):
            require(diff[np.ix_(s[i], p[i])].sum() == totals[i], "resample mismatch")
        totals.sort()
        den = diff.size * 32
        row = diff.sum(axis=1)
        col = diff.sum(axis=0)
        effects[label] = dict(
            mean=str(F(int(row.sum()), den)),
            low=quantile(totals, den, F(1, 40)),
            high=quantile(totals, den, F(39, 40)),
            positive_seeds=int((row > 0).sum()),
            tied_seeds=int((row == 0).sum()),
            positive_systems=int((col > 0).sum()),
            tied_systems=int((col == 0).sum()),
            seed_totals=row.tolist(),
        )

    for name in ("masked", "specimen"):
        compare(name + "_change", blocked[name] - full[name])
    gap = blocked["specimen"] - blocked["masked"]
    compare("ordinary_gap", gap)
    compare("gap_reduction", full["specimen"] - full["masked"] - gap)
    compare("ordinary_credit", blocked["specimen"] - blocked["assisted"])
    compare("ordinary_sampled_credit", blocked["own"] - blocked["informed"])
    for name in ("masked", "rollout", "replan"):
        compare("specimen_minus_ordinary_" + name, full["specimen"] - blocked[name])
    return {"cohort": key, "systems": n, "paired_counts": rates, "descriptive_95": effects}
