"""Sharp examples for individual constraints at identical full response laws.

Run python -B -S -m tools.rowcheck.swaps --check from the repository root.
The mathematical audit imports no benchmark modules. See swaps.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

from .verify import Independent, check, flags, ids

# n, budget, A columns, and a control that preserves ordinary response classes.
# In B flip the last response on rows zero and one. Their old words coincide.
CASES = {
    "status": (5, 2, (28, 16, 26), 19),
    "inclusion": (9, 3, (332, 432, 192, 256, 42), 67),
    "ten": (10, 3, (400, 896, 540, 992, 330), 15),
    "optional": (11, 3, (1996, 368, 1408, 1536, 170), 15),
    "fifteen": (15, 3, (25392, 31520, 31804, 32704, 22154), 223),
}


def swappable(states):
    """Every nonzero singleton word must contain a nonzero doubleton word."""
    double = [x for x, kind in enumerate(states) if x and kind == 3]
    return all(
        any(x & y == y for y in double) for x, kind in enumerate(states) if x and kind in (1, 2)
    )


def direct(states):
    """Project every cell containing the distinguished old word."""
    active = [(x, s) for x, s in enumerate(states) if x and s]
    for tests in range(len(states)):
        seen = 0
        for x, s in active:
            if x & tests == 0:
                seen |= s
        # Only one side has a rival for its member of the distinguished pair.
        if seen in (1, 2):
            return False
    return True


def columns(states):
    high = len(states)
    words = tuple(x + i * high for x, kind in enumerate(states) for i in ids(kind))
    return tuple(
        sum(((x >> j) & 1) << i for i, x in enumerate(words)) for j in range(high.bit_length())
    )


def check_prices(n, cols, totals, horizons=None):
    """Both targets' constraints over the complete family of solved subsets."""
    table = Independent(n, cols)
    check(len(table.classes) == n, "not distinct")
    totals["admitted"] += 1
    if horizons is None:
        horizons = range(min(n - 1, len(cols)) + 1)
    for b in horizons:
        totals["horizons"] += 1
        masks = table.masks(table.full, b)
        top = max(m.bit_count() for m in masks)
        solve, miss = [], []
        for target in (1, 2):
            solve.append(max((m.bit_count() for m in masks if m & target), default=-1))
            miss.append(max((m.bit_count() for m in masks if not m & target), default=-1))
        check((solve[0] < 0) == (solve[1] < 0), "reachability changed")
        if solve[0] != solve[1]:
            check(n >= 9 and len(cols) >= 5 and b >= 3, f"smaller inclusion example {n} {cols} {b}")
            totals["different_solve_prices"] += 1
        if miss[0] != miss[1]:
            check(n >= 5 and len(cols) >= 3 and b >= 2, "smaller miss example")
            totals["different_miss_prices"] += 1
        if (solve[0] == top) != (solve[1] == top):
            check(miss[solve.index(top)] < top, f"smaller optional switch {n} {cols} {b}")
            totals["costly_mandatory"] += 1
        elif (miss[0] == top) != (miss[1] == top):
            totals["mandatory_optional"] += 1
    table.masks.cache_clear()


def by_width(m):
    totals = Counter()
    for other in product(range(4), repeat=(1 << (m - 1)) - 1):
        states = (3, *other)
        totals["supports"] += 1
        eligible = direct(states)
        check(eligible == swappable(states), "ordinary word characterization")
        if eligible:
            check_prices(sum(s.bit_count() for s in states), columns(states), totals)
    return dict(totals)


def by_size(t):
    """Two additional old doubletons and t old singletons, unrestricted width."""
    # Give every nonempty subset of the non-anchor classes a slot. A menu
    # selects some slots. Keep one orientation, no constant or repeated tests.
    blocks = (12, 48, *(1 << (6 + i) for i in range(t)))
    patterns = range(1, 1 << len(blocks))
    tests = [sum(blocks[j] for j in ids(v)) for v in patterns]
    words = [sum(1 << i for i, v in enumerate(patterns) if v >> j & 1) for j in range(len(blocks))]
    totals = Counter()
    for menu in range(1 << len(tests)):
        totals["ordinary_menus"] += 1
        active = [w & menu for w in words]
        if 0 in active or len(set(active)) < len(active):
            continue
        if not all(any(w & d == d for d in active[:2]) for w in active[2:]):
            continue
        chosen = tuple(tests[i] for i in ids(menu))
        for signs in range(1 << t):
            # Give each old doubleton answers zero and one in row order.
            check_prices(6 + t, (*chosen, 42 | (signs << 6)), totals)
    return dict(totals)


def five_tests():
    """Residual cases with up to ten rows at width five and budgets three and four."""
    maps = [
        tuple(sum(1 << p[j] for j in ids(x)) for x in range(16)) for p in permutations(range(4))
    ]
    counts = {str(n): Counter() for n in range(7, 11)}
    for q in (2, 3):
        for double in combinations(range(1, 16), q):
            # Permute ordinary coordinates. If all the doubletons have a
            # common set bit, both target rows can be included at no extra
            # cost whenever either one is included.
            if any(all(x >> j & 1 for x in double) for j in range(4)):
                continue
            if double != min(tuple(sorted(p[x] for x in double)) for p in maps):
                continue
            allowed = [
                x for x in range(1, 16) if x not in double and any(x & d == d for d in double)
            ]
            for t in range(1, 11 - 2 * (q + 1)):
                for extra in combinations(allowed, t):
                    # Simultaneous e complementation fixes the first singleton answer.
                    for choices in product((1, 2), repeat=t - 1):
                        states = [0] * 16
                        for x in (0, *double):
                            states[x] = 3
                        for x, sign in zip(extra, (1, *choices), strict=True):
                            states[x] = sign
                        n = 2 * (q + 1) + t
                        check_prices(n, columns(states), counts[str(n)], (3, 4))
    return {key: dict(value) for key, value in counts.items()}


def witness(n, b, cols, _control):
    a = Independent(n, cols)
    other = (*cols[:-1], cols[-1] ^ 3)
    z = Independent(n, other)
    check(len(set(a.words)) == n and z.words == (a.words[1], a.words[0], *a.words[2:]), "swap")
    check(sorted(a.words) == sorted(z.words), "full response law")
    fixed = 0
    for s in range(1 << len(cols)):
        solved = flags(a.words, s)
        check(solved == flags(z.words, s), "named singleton flags")
        if s.bit_count() <= b:
            fixed = max(fixed, solved.bit_count())
    for h in range(len(cols) + 1):
        masks = a.masks(a.full, h)
        mapped = {((v & 1) << 1) | ((v & 2) >> 1) | (v & ~3) for v in masks}
        check(mapped == z.masks(z.full, h), "attainable family")
    result = {
        "n": n,
        "width": len(cols),
        "budget": b,
        "subsets": 1 << len(cols),
        "fixed": fixed,
        "values": [a.best(a.full, h) for h in range(len(cols) + 1)],
        "forced": a.forced(b),
    }
    check(result["forced"] == z.forced(b), "different opening values")
    for name, side in (("A", a), ("B", z)):
        report = side.report(b)
        result[name] = {
            "columns": list(side.cols),
            "attainable": report["attainable"],
            "optimal_sets": [list(ids(v)) for v in report["optimal_masks"]],
            "targets": report["rows"][:2],
        }
    return result


def package():
    """Verify the row API and confirm intentional exclusion from strict families."""
    from probefork import Table
    from probefork.realize import realize

    from .constraints import compare

    totals = Counter()
    for n, b, cols, control in CASES.values():
        for c in (cols[-1], cols[-1] ^ 3):
            totals["row_checks"] += compare(Independent(n, (*cols[:-1], c)), b)
        joint = Table(n, (*cols, cols[-1] ^ 3, control))
        try:
            realize(joint, "aperture")
        except ValueError as exc:
            if str(exc) != "arms exchangeable within old blocks":
                raise
            totals["excluded_pairs"] += 1
        else:
            raise ValueError("strict family admitted a pure within-class swap")
    return dict(totals)


def audit():
    seeds = {name: witness(*entry) for name, entry in CASES.items()}
    for name, status, price in (
        ("status", ["mandatory", "optional"], [0, 0]),
        ("inclusion", ["costly", "mandatory"], [1, 0]),
        ("ten", ["costly", "mandatory"], [1, 0]),
        ("optional", ["costly", "optional"], [1, 0]),
        ("fifteen", ["optional", "costly"], [0, 1]),
    ):
        rows = seeds[name]["A"]["targets"]
        check([r["status"] for r in rows] == status, f"wrong statuses at {name}")
        check([r["solve_loss"] for r in rows] == price, f"wrong solve prices at {name}")
    return {
        "examples": seeds,
        "by_width": {str(m): by_width(m) for m in range(1, 5)},
        "by_size": {str(t + 6): by_size(t) for t in (1, 2)},
        "five_tests": five_tests(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the numerical record")
    parser.add_argument("--package", action="store_true", help="also test public code")
    args = parser.parse_args()
    data = audit()
    if args.check:
        path = Path(__file__).with_name("evidence") / "swaps.json"
        expected = json.loads(path.read_text(encoding="utf-8"))
        check(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True), "record")
        data = {"verified": True}
    if args.package:
        data["application"] = package()
    print(json.dumps(data, indent=2))
