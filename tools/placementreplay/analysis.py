"""Combine whole 64-world experiments and resample paired systems and seeds."""

from fractions import Fraction as F

import numpy as np

from tools.unknownreplay.evidence import MEASURES
from tools.unknownreplay.statistics import Resamples, quantile

from . import BASELINES, METHODS, fingerprint, require

PRIMARY = (
    ("plan", "shared"),
    ("sample", "shared"),
    ("together", "plan"),
    ("together", "apart"),
    ("together_rl", "apart_rl"),
)
OTHER = (
    *(
        ("plan", x)
        for x in (
            "initial",
            "next",
            "near",
            "masked",
            "default",
            "assisted",
            "sample",
            "net",
            "specimen",
            "hand",
            "replan",
            "guess",
        )
    ),
    ("sample", "replan"),
    ("sample", "initial"),
    ("sample", "specimen"),
    ("together_rl", "sample"),
    *((x, "shared") for x in ("near", "next", "net", "masked", "previous", "together_rl", "apart_rl")),
)


def statistics(trace, used, changed, forced, cost, root, lo, hi):
    """Keep doubled counts for nominal claims averaged over assumed settings."""
    totals = {k: 2 * trace[k].sum(2, dtype=np.int32) for k in MEASURES[:5]}
    totals["assisted_only"] = totals["assisted"] - totals["specimen"]
    totals["ambiguity"] = totals["joint"] - totals["identified"]
    for q, key in enumerate(("assumed_claim", "unsupported", "false_name"), 2):
        totals[key] = sum(
            (trace["assumed_" + side] >= q).sum(2, dtype=np.int32) for side in ("left", "right")
        )
    totals["opens_changed"] = 64 * changed.astype(np.int32)
    totals["uses_changed"] = 2 * used.sum(2, dtype=np.int32)
    require((totals["uses_changed"] >= totals["opens_changed"]).all(), "slot use")
    selected = np.arange(root.shape[1]), root
    best = forced.reshape(-1, 7)
    floor = np.where(root >= 0, cost[selected], 0)
    totals["continuation"] = 2 * np.where(root >= 0, best[selected], 0)
    actual = totals["specimen"]
    require((actual <= totals["continuation"]).all(), "impossible continuation")
    require(
        np.all((actual != totals["continuation"]) | (totals["spent"] >= 2 * floor)),
        "attained the optimum at less than minimum cost",
    )
    for k, limit in (("low", lo), ("high", hi)):
        totals[k] = np.concatenate((actual[: len(BASELINES)], 2 * limit))
    require(np.all((totals["low"] <= actual) & (actual <= totals["high"])), "free tie envelope")
    paired = {k: x[:, ::2] + x[:, 1::2] for k, x in totals.items()}
    paired["switch"] = 128 * (root[:, ::2] != root[:, 1::2])
    optima = 2 * forced.max(2).sum(1)
    paired["both_best"] = 128 * (paired["continuation"] == optima)
    paired["both_solved"] = 128 * (paired["specimen"] == optima)
    return paired, floor


def seed_rows(key, tags, totals, floor):
    systems = totals["specimen"].shape[1]
    groups, rows, summary, costs = {}, [], [], {}
    for name in (*BASELINES, *METHODS):
        idx = [i for i, label in enumerate(tags) if label.split("-")[0] == name]
        groups[name] = totals["specimen"][idx] // 2
        costs[name] = int(floor[idx].sum())
        for i in idx:
            seed = None if name in BASELINES else int(tags[i].split("-")[1])
            row = dict(
                cohort=key,
                policy=name,
                seed=seed,
                systems=systems,
                identities=int(totals["specimen"][i].sum() // 2),
                trials=64 * systems,
            )
            rows.append(dict(**row, **{k: int(x[i].sum()) / (128 * systems) for k, x in totals.items()}))
        trials = len(idx) * systems * 64
        stats = {k: int(x[idx].sum()) / (2 * trials) for k, x in totals.items()}
        purchases = int(totals["spent"][idx].sum()) // 2
        hits = int(groups[name].sum())
        summary.append(
            dict(
                cohort=key,
                policy=name,
                systems=systems,
                trials=trials,
                seeds=0 if name in BASELINES else len(idx),
                identities=hits,
                per_purchase=hits / purchases if purchases else "",
                **stats,
            )
        )
    return groups, rows, summary, costs


def order_endpoints(shifts, sample, seeds, instruments, den, tail):
    """Bound both quantiles for every shared priority assignment, draw by draw."""
    low, high = sample.copy(), sample.copy()
    for index, variations in shifts.items():
        repeats = (instruments == index).sum(1)
        # Every column is the change across all seeds for one common order.
        # Independent selections for different resamples give outer bounds.
        for i in range(0, len(low), 1024):
            selection = slice(i, i + 1024)
            differences = (seeds[selection] @ variations).astype(np.int32)
            low[selection] += repeats[selection] * differences.min(1)
            high[selection] += repeats[selection] * differences.max(1)
    require(np.all((low <= sample) & (sample <= high)), "priority envelope")
    low.sort()
    high.sort()
    return [[quantile(x, den, p) for x in (low, high)] for p in (tail, 1 - tail)]


class Bootstrap(Resamples):
    """Independently reconstruct NumPy's bounded draws and check them against its API."""

    def __init__(self, pilot):
        self.size = 64 if pilot else 20000
        self.generator = np.random.PCG64(260092)
        self.literal = np.random.default_rng(260092)
        self.carry = np.array([], np.uint32)

    def contrasts(self, cohort, groups, changes):
        runs, n = groups["plan"].shape
        a, b = self.draw(runs), self.draw(n)
        mult = np.eye(runs, dtype=np.float64)[a].sum(1)
        rows, endpoints = [], {}
        for left, right in PRIMARY + OTHER:
            primary = cohort == "aperture" and (left, right) in PRIMARY
            delta = groups[left] - groups[right]
            require(delta.shape == (runs, n) and np.abs(delta).max() <= 64, "sample size")
            # The exact seed sums are at most 1536, and all terms are integers.
            weighted = (mult @ delta).astype(np.int32)
            sample = np.take_along_axis(weighted, b, axis=1).sum(1)
            for j in (0, self.size // 2, self.size - 1):
                require(delta[np.ix_(a[j], b[j])].sum() == sample[j], "pairing changed")
            tail = F(1, 200 if primary else 40)
            den = 64 * runs * n
            if changes and (left, right) in PRIMARY:
                key = left + "-" + right
                endpoints[key] = order_endpoints(changes[key], sample, mult, b, den, tail)
            sample.sort()
            signs = delta.sum(1)
            rows.append(
                dict(
                    cohort=cohort,
                    left=left,
                    right=right,
                    primary=primary,
                    coverage=float(1 - 2 * tail),
                    difference=int(delta.sum()) / den,
                    low=float(F(quantile(sample, den, tail))),
                    high=float(F(quantile(sample, den, 1 - tail))),
                    positive=int((signs > 0).sum()),
                    negative=int((signs < 0).sum()),
                    ties=int((signs == 0).sum()),
                )
            )
        return rows, [fingerprint(x) for x in (a, b)], endpoints
