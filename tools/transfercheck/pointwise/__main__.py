"""Certify exact first-opening rates for scalar and whole-menu rules.

Run from the checkout with python -m tools.transfercheck.pointwise. Only the
input pairs, feature bank and parent verifier are needed. No model or event
arrays enter this proof. The seven-test result is a separate diagnostic.
"""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from .. import POPULATION, RESULTS, check_inputs, digest, require
from ..features import code, restricted
from ..inputs import cuts, seven, six

# High to low, using zero-based IDs from each sorted feature bank. Assign
# score zero to every omitted ID. These are retrospective witnesses, found
# greedily by minimizing loss per unresolved menu the next feature covers.
# Optimality follows from the checks below and needs no greedy assumption.
PRIORITIES = {
    "six": {
        "full": (
            306,
            310,
            304,
            308,
            6904,
            6912,
            6920,
            6927,
            6936,
            6924,
            6930,
            6933,
            6929,
            6944,
            262,
            263,
            271,
            6913,
            6915,
            235,
            6922,
            6952,
            6917,
            6871,
            6937,
            6868,
            6935,
            6925,
            6989,
            6993,
            6999,
            7002,
            6964,
            6958,
            6980,
            6991,
            6995,
            7000,
            6960,
            6982,
            6987,
            6996,
            6998,
            7009,
            7011,
            6983,
            6988,
            6992,
            1599,
            1619,
            1610,
            1613,
            1618,
            1622,
            1596,
            1601,
            1611,
            1620,
            5497,
            5493,
        ),
        "restricted": (
            303,
            307,
            305,
            309,
            6934,
            6926,
            6916,
            6910,
            6923,
            6919,
            6943,
            6866,
            6869,
            6901,
            6921,
            6931,
            6945,
            6990,
            6981,
            6997,
            6979,
            6994,
            7001,
            6959,
            6985,
            6962,
            7008,
            7010,
            1597,
            1612,
            1621,
            1595,
            1616,
            1600,
            1608,
            5496,
            5492,
        ),
    },
    "seven": {"full": (750, 638), "restricted": (637,)},
}


def opening_ids(p, lookup, limited):
    m = len(p.q[0])
    menus = []
    for rows in p.words:
        support = sum(1 << w for w in rows)
        raw = (code(support, column, p.n, m, 3) for column in cuts(m))
        menus.append(tuple(lookup[restricted(x) if limited else x] for x in raw))
    return tuple(menus)


def ceilings(menus, counts):
    """Bounds in total certified rows across two arms for one priority.

    If all candidates optimal in either arm keep their own features, their
    relative ranking is unchanged for any scalar rule with common priority.
    Disjoint optimal sets then force a miss on at least one arm. A whole-menu
    rule faces this constraint when the full indexed observations agree.
    """
    x, y = menus
    a, b = counts
    left = {j for j, v in enumerate(a) if v == max(a)}
    right = {j for j, v in enumerate(b) if v == max(b)}
    require(left.isdisjoint(right), "overlapping optimal openings")
    frozen = all(x[j] == y[j] for j in left | right)
    ideal = max(a) + max(b)
    shared = max(u + v for u, v in zip(a, b, strict=True))
    whole = shared if x == y else ideal
    scalar = min(whole, ideal - int(frozen))
    return whole, scalar, shared


def constrain(table, menus, counts):
    """Intersect feasible winners for each unordered menu, including duplicates."""
    a, b = counts
    x, y = menus
    if x == y:
        tasks = [(x, tuple(u + v for u, v in zip(a, b, strict=True)))]
    else:
        tasks = [(x, a), (y, b)]
    for menu, values in tasks:
        avoid = {f for f, v in zip(menu, values, strict=True) if v != max(values)}
        winners = table.setdefault(tuple(sorted(menu)), set(menu))
        winners.difference_update(avoid)
        require(winners, "whole-menu upper bound lacks a uniform-tie witness")


def witness(menus, counts, scores, orders, target):
    """Every priority must attain the scalar bound, even if the top ID repeats."""
    tied = []
    for menu in menus:
        values = tuple(scores.get(f, 0) for f in menu)
        best = max(values)
        require(best > 0, "witness omitted a menu")
        tied.append({j for j, v in enumerate(values) if v == best})
    a, b = counts
    for order in orders:
        i, j = (next(k for k in order if k in winners) for winners in tied)
        require(a[i] + b[j] == target, f"scalar witness failed on {menus}, order {order}")


def annotate(records, lookup, priorities, limited):
    m = len(next(iter(records.values()))[0].q[0])
    orders = list(permutations(range(m)))
    scores = {x: i for i, x in enumerate(reversed(priorities), 1)}
    require(len(scores) == len(priorities) and scores.keys() <= set(lookup.values()), "bad order")
    groups = {}
    total = Counter()
    by_size = {}
    mass = 0
    for n, pairs in records.items():
        extras, values = [], Counter()
        matched = 0
        weight = sum(p.weight for p in pairs)
        mass += weight
        for i, p in enumerate(pairs, 1):
            menus = opening_ids(p, lookup, limited)
            whole, scalar, shared = ceilings(menus, p.q)
            constrain(groups, menus, p.q)
            witness(menus, p.q, scores, orders, scalar)
            same = menus[0] == menus[1]
            matched += p.weight * same
            if whole > scalar:
                extras.append(
                    {
                        "record_within_size": i,
                        "weight": p.weight,
                        "feature_ids": menus,
                        "forced_counts": p.q,
                        "joint_loss": whole - scalar,
                    }
                )
            for label, count in (("whole", whole), ("scalar", scalar), ("shared", shared)):
                values[label] += Fraction(p.weight * count, 2 * n)
        total.update(values)
        by_size[n] = {
            "pairs": weight,
            "same_indexed_features": matched,
            "additional_conflicts": extras,
            **{name: str(value / weight) for name, value in values.items()},
        }
    return {
        "orders": len(orders),
        "sizes": by_size,
        "menu_groups": len(groups),
        "extra_loss": str((total["whole"] - total["scalar"]) / mass),
        **{name: str(value / mass) for name, value in total.items()},
    }


def verify():
    check_inputs()
    folder = RESULTS / "namedsix"
    require(digest(folder / "population.tsv") == POPULATION, "population changed")
    receipt = json.loads(Path(__file__).parents[1].joinpath("verified.json").read_bytes())
    evidence = {}
    for label, records in (("six", six(folder / "population.tsv")), ("seven", seven())):
        with np.load(folder / label / "logits.npz", allow_pickle=False) as archive:
            bank = archive["bank"]
        pin = sha256(bank.tobytes()).hexdigest()
        require(pin == receipt["banks"][label]["sha256"], "different canonical bank")
        lookup = {row.tobytes(): i for i, row in enumerate(bank)}
        entry = {"feature_bank_sha256": pin}
        for name, order in PRIORITIES[label].items():
            result = annotate(records, lookup, order, name == "restricted")
            control = receipt["controls"]["six" if label == "six" else "38"]
            require(result["whole"] == control[name], "whole-menu bound disagrees")
            require(result["shared"] == control["shared"], "shared control disagrees")
            entry[name] = result
        evidence[label] = entry
    return evidence


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
