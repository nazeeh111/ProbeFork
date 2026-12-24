"""Audit transfer from the generated cohorts to the paper's stronger matching conditions.

Run from the full repository root. No optional packages are needed. Each count
is a number of generated families. Each family has two refined menus. These
counts are conditional on the released cohorts and their screening rules.
"""

import gzip
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

COHORTS = {"matched": 1536, "optics": 320, "stress-circuit": 128, "stress-optics": 80}


def partition(full, cols):
    groups = [full]
    for col in cols:
        groups = [part for g in groups for part in (g & col, g & ~col) if part]
    return sorted(groups)


def audit(task):
    a, b = (task["columns"][k] for k in ("left", "right"))
    n, slot = task["n"], task["family"]["slot"]
    full = (1 << n) - 1
    if [i for i, pair in enumerate(zip(a, b, strict=True)) if pair[0] != pair[1]] != [slot]:
        raise ValueError("Expected exactly one changed slot")
    blocks = partition(full, a)
    if blocks != partition(full, b):
        raise ValueError("Inconsistent complete partition")
    terminal = set(blocks)
    # Direct labeled check. Both versions agree on every query without the
    # changed slot. For each old test, compare the four cells with it.
    strata = Counter()
    for block in terminal:
        strata[block.bit_count()] |= block
    for i in range(len(a)):
        if i == slot:
            continue
        plus, minus = full & a[i], full & ~a[i]
        if any(
            (side & a[slot] & g).bit_count() != (side & b[slot] & g).bit_count()
            for side in (plus, minus)
            for g in strata.values()
        ):
            raise ValueError("Pair laws differ")
    out = Counter(total=1, distinct=int(len(blocks) == n))
    first = {"profile": None, "certified": None, "names": None}
    old = task["columns"]["base"]
    if a[:slot] + a[slot + 1 :] != old:
        raise ValueError("Base differs")
    # Project every candidate onto the common part of each relevant batch.
    # Refine once with the changed test in both configurations.
    for k in range(len(old) + 1):
        for selected in combinations(old, k):
            common = partition(full, selected)
            cells = tuple(
                sorted(part for g in common for part in (g & c, g & ~c) if part)
                for c in (a[slot], b[slot])
            )
            left, right = (sorted(map(int.bit_count, groups)) for groups in cells)
            if first["profile"] is None and left != right:
                first["profile"] = k + 1
            cert_a, cert_b = (set(groups) & terminal for groups in cells)
            if first["names"] is None and cert_a != cert_b:
                first["names"] = k + 1
            if first["certified"] is None and sum(map(int.bit_count, cert_a)) != sum(
                map(int.bit_count, cert_b)
            ):
                first["certified"] = k + 1
            if all(first.values()):
                break
        if all(first.values()):
            break
    for key, size in first.items():
        out[f"{key}_first_diff_{size or 'never'}"] = 1
    return out


def cohort(name, expected):
    total = Counter()
    with gzip.open(Path("results/datasets") / (name + ".jsonl.gz"), "rt") as stream:
        for raw in stream:
            total.update(audit(json.loads(raw)))
    if total["total"] != expected:
        raise ValueError("Wrong cohort size")
    return dict(sorted(total.items()))


if __name__ == "__main__":
    print(json.dumps({k: cohort(k, n) for k, n in COHORTS.items()}, indent=2))
