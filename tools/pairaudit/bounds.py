"""Independent joint oracle for the correspondence panels.

Use one bit per possible success set. Keep all attainable sets through the
root, without pruning during tree enumeration. A subset transform at the
root identifies maximal sets. A second pass rebuilds all witness actions.
"""

from __future__ import annotations

import argparse
import json
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from .cohorts import DESIGNS, FOLDER, check, raw, read_cohort

N = 16
ALL = (1 << N) - 1
# At bit index x the following integer mask is set precisely when
# the ith element occurs in the subset encoded by x.
AXES = [(((1 << (1 << N)) - 1) // ((1 << (1 << i)) + 1)) << (1 << i) for i in range(N)]


def positions(bits):
    while bits:
        one = bits & -bits
        yield one.bit_length() - 1
        bits -= one


def maximal(bits):
    strict = 0
    for i, axis in enumerate(AXES):
        strict |= ((bits | strict) & axis) >> (1 << i)
    return tuple(sorted(positions(bits & ~strict), key=lambda s: (-s.bit_count(), s)))


def attainable(columns):
    """Return an exact success family for every local state and horizon."""

    @cache
    def visit(live, h):
        cuts = [c & live for c in columns if 0 < (c & live) < live]
        if not cuts:
            return 1 << live
        outcomes = 1  # An immediate stop in an unresolved class earns zero.
        if h:
            for yes in cuts:
                left, right = visit(yes, h - 1), visit(live - yes, h - 1)
                if left.bit_count() > right.bit_count():
                    left, right = right, left
                # Branch labels are disjoint so a union of masks adds them.
                for s in positions(left):
                    outcomes |= right << s
        return outcomes

    return visit


def trace(columns, reach, requested, horizon):
    """The archived witness takes the first test supporting the selected set."""
    tree = np.full((N, horizon), -1, np.int8)
    todo = [(ALL, horizon)]
    actual = 0
    while todo:
        live, h = todo.pop()
        actions = [j for j, c in enumerate(columns) if 0 < (live & c) < live]
        if not actions:
            actual |= live
            continue
        if not h:
            continue
        for j in actions:
            yes = live & columns[j]
            branches = (yes, live - yes)
            if all((reach(s, h - 1) >> (requested & s)) & 1 for s in branches):
                tree[list(positions(live)), horizon - h] = j
                todo.extend((s, h - 1) for s in branches)
                break
        else:
            raise ValueError("unrealizable success set")
    check(actual == requested, "witness fails to realize selected successes")
    return tree


def pair(frontiers):
    """Lexicographic maximizers, including deterministic mask tie breaking."""
    candidates = list(product(*frontiers))

    def utility(choice):
        x, y = choice
        return ((x & y).bit_count(), x.bit_count() + y.bit_count())

    return (max(candidates, key=utility), max(candidates, key=lambda t: utility(t)[::-1]))


def load(path, columns, horizon):
    with np.load(path, allow_pickle=False) as file:
        check(len(file.files) == 4, "reference schema")
        data = dict(file)
    size = len(columns)
    check(
        data["columns"].dtype == np.uint32 and np.array_equal(data["columns"], columns),
        "wrong reference systems",
    )
    for key, dtype, dims in (
        ("frontier", np.int32, (size, 2)),
        ("wins", np.uint32, (size, 2, 2)),
        ("traces", np.int8, (size, 2, 2, N, horizon)),
    ):
        check(data[key].shape == dims and data[key].dtype == dtype, "reference " + key)
    return data


def solve(folder, name):
    records = read_cohort(folder, name)
    columns = np.array(
        [[r["columns"][side] for side in ("left", "right")] for r in records], np.uint32
    )
    files = {h: folder / "reference" / f"{name}-{h}.npz" for h in (3, 4)}
    stored = {h: load(path, columns, h) for h, path in files.items()}
    detail = {}
    for h in (3, 4):
        detail[str(h)] = {
            "archive": raw(files[h]),
            "systems": len(records),
            "local_masks": 0,
            "max_masks_per_menu": 0,
            "max_frontier": 0,
            "tree_pairs": 0,
            "max_joint": 0,
            "max_joint_at_marginal_optima": 0,
            "joint_gain_positive": 0,
            "largest_joint_gain": 0,
            "max_total": 0,
            "max_total_at_joint_optimum": 0,
        }
    for i, menus in enumerate(columns.tolist()):
        oracles = [attainable(tuple(c)) for c in menus]
        for h in (3, 4):
            ref = stored[h]
            item = detail[str(h)]
            sets = [f(ALL, h) for f in oracles]
            fronts = [maximal(s) for s in sets]
            winners = pair(fronts)
            lengths = list(map(len, fronts))
            check(lengths == ref["frontier"][i].tolist(), "incorrect frontier size")
            check(np.array_equal(winners, ref["wins"][i]), "incorrect optimal joint masks")
            for role, solution in enumerate(winners):
                for side, mask in enumerate(solution):
                    path = trace(menus[side], oracles[side], mask, h)
                    check(
                        np.array_equal(path, ref["traces"][i, role, side]),
                        "different joint-oracle path",
                    )
            matched, solo = [(a & b).bit_count() for a, b in winners]
            cost, max_count = [a.bit_count() + b.bit_count() for a, b in winners]
            check(matched >= solo and cost <= max_count, "joint or marginal ceiling")
            check((matched == solo) == (cost == max_count), "tie breaking priorities")
            item["local_masks"] += sum(x.bit_count() for x in sets)
            item["max_masks_per_menu"] = max(
                item["max_masks_per_menu"], *(x.bit_count() for x in sets)
            )
            item["max_frontier"] = max(item["max_frontier"], *lengths)
            item["tree_pairs"] += lengths[0] * lengths[1]
            item["max_joint"] += matched
            item["max_joint_at_marginal_optima"] += solo
            item["joint_gain_positive"] += int(matched > solo)
            item["largest_joint_gain"] = max(item["largest_joint_gain"], matched - solo)
            item["max_total"] += max_count
            item["max_total_at_joint_optimum"] += cost
        for oracle in oracles:
            oracle.cache_clear()
    return detail


def audit(folder):
    return {key: solve(folder, key) for key in DESIGNS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    print(json.dumps(audit(p.parse_args().folder), indent=2))
