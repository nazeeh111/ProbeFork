"""Compute public and privileged prices before opening their saved values."""

from __future__ import annotations

from collections import Counter

from .inputs import digest, require, rows, views
from .planner import fixed, geometry, optimal


def series(name, only_training=False):
    systems = rows(name)
    if only_training:
        require(name == "train", "development controls require training data")
        systems = systems[:32]
    for row in systems:
        tables = views(row)
        score = optimal(tables)
        score["fixed"] = fixed(tables)
        structure = geometry(tables, row["family"]["slot"])
        require(score["specimen"] >= score["fixed"], "fixed advantage")
        yield row["id"], score, structure


def columns(records):
    names = tuple(records[0][1])
    return {k: [stats[k] for _, stats, _ in records] for k in names}


def summarize(records):
    totals, physical, prices = Counter(), Counter(), Counter()
    for _, stats, geometry_ in records:
        totals.update(stats)
        physical.update(geometry_)
        s = stats["specimen"]
        prices.update(
            benefit_adaptation=s > stats["fixed"],
            planning_value=stats["known"] > stats["assisted"],
            reader_value=stats["assisted"] > s,
            mandatory_transfer_loss=stats["high"] < s,
            mandatory_transfer_loss_at_low_cost=stats["cheap_high"] < s,
            avoidable_transfer_loss=stats["low"] < stats["high"],
            avoidable_transfer_loss_at_low_cost=stats["cheap_low"]
            < stats["cheap_high"],
            informative_tie_break=stats["cheap_low"] > stats["low"]
            or stats["cheap_high"] < stats["high"],
            hidden_erases_full_proof=geometry_["structural"] > 0,
        )
    require(totals["full_specimen"] == physical["specimen"], "structural ceiling")
    return dict(
        systems=len(records),
        worlds=len(records) * 32,
        values=dict(totals),
        physical=dict(physical),
        strict=dict(prices),
        row_digest=digest(records),
    )


def same(observed, expected):
    require(set(observed) == set(expected), "wrong price inventory")
    for key, want in expected.items():
        require(len(observed[key]) == len(want), key, "wrong length")
        for i, (x, y) in enumerate(zip(observed[key], want, strict=True)):
            require(type(x) is int and x == y, "wrong price", key, i, x, y)


def archive(path, expected):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate array")
        arrays = {field: z[field] for field in z.files}
    for field, a in arrays.items():
        require(
            a.ndim == 1 and a.dtype.kind == "i" and a.dtype.itemsize == 4,
            "wrong integer type or shape",
            field,
        )
    seen = {field: a.tolist() for field, a in arrays.items()}
    same(seen, expected)
    return sum(map(len, seen.values()))


def damage_test():
    # A changed cheap endpoint can still satisfy every nesting inequality.
    expect = columns(list(series("train", only_training=True)))
    checks = []
    for key in expect:
        changed = {k: vals[:] for k, vals in expect.items()}
        if key == "cheap_low":
            changed[key] = changed["low"][:]
            require(changed[key] != expect[key], "control needs strict endpoint")
        else:
            changed[key][0] += 1
        try:
            same(changed, expect)
        except ValueError as err:
            require(err.args[:2] == ("wrong price", key), "wrong rejection")
            checks.append(key)
        else:
            raise AssertionError("damage passed", key)
    return sorted(checks)


def compute():
    cohorts = ("aperture", "phase", "homometry", "rewire", "adder")
    return {name: list(series(name)) for name in cohorts}
