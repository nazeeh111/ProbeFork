"""Exact finite-population averages and conditional, paired seed inference."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from math import factorial

import numpy as np

from . import NAMES, RESTRICTED, require


def information(graphs):
    """Optimize a shared decision for every distinct unordered root observation.

    A test represented d times in a menu contributes 1/d of its forced
    continuation value to the score of its feature. Sum across all arms with
    the same multiset *before* maximizing over feature choices.
    """
    mass = sum(p.weight for g in graphs for p in g.pairs)
    totals = Counter()
    modes = ("full", "restricted")
    same, unordered = Counter(), Counter()
    groups = {mode: defaultdict(Counter) for mode in modes}
    for g in graphs:
        for i, p in enumerate(g.pairs):
            scale = Fraction(p.weight, 2 * p.n * mass)
            a, b = p.q
            totals["oracle"] += scale * (max(a) + max(b))
            totals["oracle_tests"] += scale * sum(p.cost)
            totals["fixed"] += 2 * scale * p.fixed
            totals["shared"] += scale * max(x + y for x, y in zip(a, b, strict=True))
            totals["random"] += scale * (sum(a) + sum(b)) / g.m
            for k, mode in enumerate(modes):
                x, y = g.ids[k, 2 * i : 2 * i + 2].tolist()
                same[mode] += (x == y) * p.weight
                unordered[mode] += (sorted(x) == sorted(y)) * p.weight
                for menu, forced in ((x, a), (y, b)):
                    credit = groups[mode][tuple(sorted(menu))]
                    for feature, count in zip(menu, forced, strict=True):
                        credit[feature] += scale * count / menu.count(feature)

    result = {"ordered_pairs": mass, "orbits": sum(len(g.pairs) for g in graphs)}
    for label in modes:
        totals[label] = sum(max(actions.values()) for actions in groups[label].values())
        result[label + "_groups"] = len(groups[label])
        result[label + "_same"] = same[label]
        result[label + "_unordered"] = unordered[label]
    require(
        same["restricted"] == mass
        and totals["random"] <= totals["restricted"] <= min(totals["full"], totals["shared"])
        and max(totals["full"], totals["shared"]) <= totals["oracle"],
        "inconsistent observation limit",
    )
    return result | dict(totals)


def contributions(g, observations):
    """Sum over row, priority and arm within each size, retaining exact weights."""
    weights = np.asarray([p.weight for p in g.pairs], dtype="i8")
    q = np.asarray([v for p in g.pairs for v in p.q], dtype="i8")
    orders = factorial(g.m)
    roots = np.arange(g.roots)[:, None]

    def total(values):
        return Fraction(int(weights @ values.sum(1, dtype="i8")), orders)

    def rows(values):
        return total(values[::2].astype("i8") + values[1::2]) / (2 * g.n)

    answer = {}
    for name, trial in zip(NAMES, observations, strict=True):
        for prefix, k in (("", 0), ("step_", 3)):
            root, solved, cost = (trial[..., j] for j in range(k, k + 3))
            opened = q[roots, root]
            best = opened == q.max(axis=1)[:, None]
            changed = root[::2] != root[1::2]
            if not prefix and name.partition(":")[0] in (*RESTRICTED, "entropy", "last"):
                require(not changed.any(), f"restricted observation changed opening at {name}")
            if prefix and name == "last":
                # With two tests left, a lookahead using an exact final purchase
                # must attain the forced continuation count on each arm.
                require(np.array_equal(solved, opened), "suboptimal exact-last continuation")
            require(
                (solved <= opened).all() and (cost >= g.n).all() and (cost <= 3 * g.n).all(),
                f"impossible success or cost for {prefix}{name}",
            )
            answer[prefix + name] = {
                "opening": rows(opened),
                "success": rows(solved),
                "tests": rows(cost),
                "switch": total(changed),
                "both": total(best[::2] & best[1::2]),
            }
    return answer


def summarize(info, parts):
    by_seed, means = {}, {}
    for name in parts[0]:
        row = {
            key: sum(p[name][key] for p in parts) / info["ordered_pairs"] for key in parts[0][name]
        }
        row.update(margin=row["opening"] - info["shared"], realized=row["success"] - info["shared"])
        policy, _, seed = name.partition(":")
        if not policy.startswith("step_"):
            limited = policy in (*RESTRICTED, "entropy", "last")
            limit = info["restricted" if limited else "full"]
            require(row["opening"] <= limit, f"direct policy exceeds observation limit at {name}")
        by_seed.setdefault(policy, {})[seed] = row
    for policy, members in by_seed.items():
        means[policy] = {
            key: sum(value[key] for value in members.values()) / len(members)
            for key in next(iter(members.values()))
        }
    return by_seed, means


@cache
def seed_draws():
    rng = np.random.default_rng(398729)
    return tuple(rng.integers(12, size=(20_000, 12)) for _ in range(2))


def interval(values, strict):
    """Resample only the paired optimization seed. Intervals are pointwise."""
    require(len(values) == 12, "bootstrap needs all 12 seeds")
    x = np.asarray(values, dtype="f8")
    draws = seed_draws()[int(strict)]
    distribution = x[draws].mean(axis=1)
    lo, hi = np.percentile(distribution, [2.5, 97.5])
    return {"estimate": x.mean(), "lo": lo, "hi": hi, "favoring": int((x > 0).sum())}
