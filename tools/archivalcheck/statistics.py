"""Group-balanced rates, exact count contrasts and paired two-way resampling."""

import numpy as np

from .decisions import METHODS, SEEDS
from .measurements import SOURCES, check

LABELS = (*METHODS, "hand", "initial", "plan", "sample")
COMPARISONS = (
    ("plan", "initial"),
    ("sample", "initial"),
    ("plan", "sample"),
    ("plan", "hand"),
    ("plan", "rollout"),
    ("plan", "replan"),
    ("plan", "public"),
    ("sample", "public"),
)


def summary(data, label):
    tags = [label] if label in METHODS or label == "hand" else [f"{label}-{seed}" for seed in SEEDS]
    groups = len(data) // 4
    records = [[x["runs"][tag] for x in data] for tag in tags]
    totals = {k: 0 for k in ("assisted", "spent")}
    for seed in records:
        for t in seed:
            totals["assisted"] += t["assisted"].bit_count()
            totals["spent"] += sum(t["spent"])
    scores = np.array([[r["public"].bit_count() for r in seed] for seed in records], dtype=np.int64)
    by_group = scores.reshape(len(tags), groups, 4).sum(axis=2)
    # Every original group is represented by exactly four designs.
    check(by_group.shape[1] > 1, "no leave-one-group-out comparison")
    return by_group, dict(worlds=scores.size * 32, public=int(scores.sum()), **totals)


def contrasts(x, y, score, names):
    """Evaluate all Cartesian products in blocks using integer coefficients."""
    draws = len(x)
    width = y.shape[1]
    count = len(SEEDS) * width
    check(x.shape == (20000, 24) and y.shape[0] == draws, "resampling dimensions")
    ones = np.ones((len(SEEDS), width), dtype=np.int64)
    deltas = np.stack([(score[u] - score[v]) * ones for u, v in names])
    totals = deltas.sum(axis=(1, 2))
    denom = 4 * 32
    jack = (totals[:, None] - deltas.sum(1)) / (denom * len(SEEDS) * (width - 1))
    lifted = deltas.reshape(len(names), count)
    measured = []
    for i in range(0, draws, 512):
        # Every drawn seed is paired with every drawn group.
        ix = (width * x[i : i + 512, :, None] + y[i : i + 512, None, :]).reshape(-1, count)
        rows = np.repeat(np.arange(len(ix)), count)
        freq = np.bincount(ix.ravel() + count * rows, minlength=count * len(ix)).reshape(-1, count)
        measured.append(freq @ lifted.T)
    raw = np.sort(np.concatenate(measured), axis=0)

    def percentile(p):
        rank = p * (draws - 1) / 1000
        lo = int(rank)
        return (raw[lo] + (rank - lo) * (raw[lo + 1] - raw[lo])) / (denom * count)

    low, high = percentile(25), percentile(975)
    return [
        {
            "left": left,
            "right": right,
            "delta": float(totals[i] / (denom * count)),
            "low": float(low[i]),
            "high": float(high[i]),
            "omit_min": float(jack[i].min()),
            "omit_max": float(jack[i].max()),
        }
        for i, (left, right) in enumerate(names)
    ]


def statistics(rows):
    rng = np.random.default_rng(261202)
    out = {}
    for src in SOURCES:
        study = [r for r in rows if r["domain"] == src]
        groups = len(study) // 4
        check(
            [r["group"] for r in study] == [g for g in range(groups) for _ in range(4)],
            "unbalanced or unsorted design",
        )
        x = rng.integers(len(SEEDS), size=(20000, len(SEEDS)))
        y = rng.integers(groups, size=(20000, groups))
        rates, limits, values, pairs = {}, {}, {}, []
        for h in ("3", "4"):
            applications = [r["runs"][h] for r in study]
            bounds = [u["limits"] for u in applications]
            for label in LABELS:
                key = label + h
                values[key], rates[key] = summary(applications, label)
            pairs.extend((a + h, b + h) for a, b in COMPARISONS)
            counts = {
                k: sum(b[k] for b in bounds)
                for k in (
                    "public",
                    "public_cost",
                    "assisted",
                    "assisted_cost",
                    "low",
                    "high",
                    "cheap_low",
                    "cheap_high",
                )
            }
            for label in ("public", "assisted"):
                s = rates[label + h]
                check(
                    (s[label], s["spent"]) == (counts[label], counts[label + "_cost"]),
                    "incorrect optimal replay",
                )
            proof_sizes = [v for r in study for v in r["minimum"]]
            affordable = sum(v <= int(h) for v in proof_sizes)
            limits[h] = dict(
                **counts,
                never=proof_sizes.count(8),
                costly=sum(int(h) < v < 8 for v in proof_sizes),
                affordable=affordable,
                shared_loss=affordable - counts["public"],
                conflict=sum(b["public"] > b["high"] for b in bounds),
                cheap_conflict=sum(b["public"] > b["cheap_high"] for b in bounds),
            )
        pairs.extend((label + "4", label + "3") for label in ("plan", "sample"))
        out[src] = {
            "groups": groups,
            "designs": len(study),
            "rates": rates,
            "limits": limits,
            "contrasts": contrasts(x, y, values, pairs),
        }
    return out
