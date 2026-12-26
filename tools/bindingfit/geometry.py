"""Standard-library control. Recompute fixed witnesses and uniform policy values exactly."""

from __future__ import annotations

import argparse
import gzip
import json
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from math import lcm
from pathlib import Path

from . import DESIGN, PLAN, PROJECTION, STRICT, digest, require

D = lcm(1, 2, 3, 4, 5)


def uniform(columns):
    """Weights per branch sum to D. Continue charging only until a singleton or the cap."""
    @cache
    def walk(live, h):
        names = live.bit_count()
        if names == 1 or not h:
            return int(names == 1)*D**h, 0
        child = [live & mask for mask in columns if 0 < (live & mask) < live]
        factor = D // len(child)
        count, tests = 0, names * D**h
        for left in child:
            for bit in (left, live ^ left):
                w, q = walk(bit, h-1)
                count += w*factor
                tests += q*factor
        return count, tests

    out = walk(65535, 3)
    walk.cache_clear()
    return out


def assignments(columns, tests):
    for outcome in product((0, 1), repeat=len(tests)):
        live = 65535
        for j, bit in zip(tests, outcome, strict=True):
            live &= columns[j] if bit else ~columns[j]
        yield live


def witnesses(columns):
    """Store the mask of isolated names on each fixed triple and project those sets."""
    wins = {}
    for triple in combinations(range(5), 3):
        wins[triple] = sum(w for w in assignments(columns, triple) if w.bit_count() == 1)
    union, total, cells = [], [], bytearray(100)
    for j, a in combinations(range(5), 2):
        possible = [v for k, v in wins.items() if j in k and a in k]
        first, second, third = possible
        union.append((first | second | third).bit_count())
        total.append(sum(x.bit_count() for x in possible))
        for idx, live in enumerate(assignments(columns, (j, a))):
            b, c = divmod(idx, 2)
            value = sum((live & isolated).bit_count() for isolated in possible)
            cells[20*j+10*b+2*a+c] = cells[20*a+10*c+2*j+b] = value
    return union, total, cells


def study():
    require(digest(DESIGN / "PROTOCOL.md") == PLAN and digest(STRICT) == PROJECTION,
            "changed study inputs")
    vectors, menus, d_value = sha256(), sha256(), sha256()
    groups = systems = distinct = altered = solved = cost = 0
    with gzip.open(STRICT, "rb") as source:
        for line in source:
            if line.split(None, 1)[0] != b"16":
                continue
            _, weight, a, b = map(int, line.split())
            results = []
            for support in (a, b):
                rows = [x+16*e for x in range(16) for e in (0, 1) if support >> (x+16*e) & 1]
                require(len(rows) == 16, "wrong size")
                menus.update(bytes(rows))
                cols = [sum(1 << i for i, w in enumerate(rows) if w >> j & 1) for j in range(5)]
                hits, charges = uniform(cols)
                solved += hits*weight
                cost += charges*weight
                d_value.update(hits.to_bytes(4, "little"))
                results.append(witnesses(cols))
                vectors.update(results[-1][2])
            (u, t, c), (v, other, d) = results
            require(t == other and c != d, "incorrect intervention")
            groups += 1
            systems += weight
            distinct += int(u != v)
            altered += weight * (u != v)
    require((groups, systems) == (1560, 161280), "incomplete training set")
    denom = systems * 2 * 16 * D**3
    return {
        "union_totals_differ": {"records": distinct, "weight": altered},
        "H_totals_differ": {"records": 0, "weight": 0},
        "H_cells_differ": {"records": groups, "weight": systems},
        "word_order_sha256": menus.hexdigest(),
        "H_sha256": vectors.hexdigest(),
        "uniform_informative": {
            "certification": str(Fraction(solved, denom)),
            "mean_purchases": str(Fraction(cost, denom)),
            "per_arm_numerators_sha256": d_value.hexdigest(),
            "per_arm_denominator": 16*D**3,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    report = study()
    if not parser.parse_args().emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(report == expected, "geometry changed")
    print(json.dumps(report, sort_keys=True, indent=2))
