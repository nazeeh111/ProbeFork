"""A common-opening test with named singleton sets and equal adaptive optima."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from .minimum import TESTS, WORDS, changes, interval, last, matched, profile_tests, unchanged
from .verify import Independent, check, ids, inspect

PRESCRIBED = (156646, 230392, 260992, 261376, 261632, 86869, 176309, 6271)
COLUMNS = (46349514, 49492172, 50577408, 66846960, 67108608, 44739238, 43685209, 65521)


def prescribed():
    """Smallest example in which one prescribed purchase has a different value."""
    item = inspect(18, PRESCRIBED, 2, 3)
    for key, end in zip(("left", "right"), PRESCRIBED[-3:-1], strict=True):
        solver = Independent(18, (*PRESCRIBED[:-3], end))
        item[key] = solver.forced(3)
        check(solver.report(3)["optimum"] == item["fixed"] == 4, "prescribed optimum")
    check(item["left"] == [4] * 6 and item["right"] == [4] * 5 + [3], "prescribed scores")
    return item


def witness():
    item = inspect(26, COLUMNS, 2, 3)
    roots = []
    for label, col in zip(("left", "right"), COLUMNS[-3:-1], strict=True):
        algo = Independent(26, (*COLUMNS[:-3], col))
        report = algo.report(3)
        scores = algo.forced(3)
        roots.append(scores)
        item[label] = {
            "forced": scores,
            "optimum": report["optimum"],
            "optimal_sets": [list(ids(mask)) for mask in report["optimal_masks"]],
        }
    a, b = roots
    common = max(x + y for x, y in zip(a, b, strict=True))
    check(max(a) == max(b) == 4 and common == 7 and item["fixed"] == 2, "opening witness")
    item["common_best_sum"] = common
    return item


def candidates(available, needs, room, selected=0):
    """Branch on the first selected member of a pending requirement."""
    if not needs:
        bits = tuple(1 << i for i in ids(available))
        for k in range(room + 1):
            for chosen in combinations(bits, k):
                yield selected | sum(chosen)
    elif room:
        zone = min((available & clause for clause in needs), key=int.bit_count)
        while zone:
            bit = zone & -zone
            # All earlier elements in this zone are excluded on later branches.
            available ^= bit
            zone ^= bit
            rest = tuple(clause for clause in needs if not bit & clause)
            yield from candidates(available, rest, room - 1, selected | bit)


def admissible(f, g, limit):
    """Use empty intervals to check colorability, with a distance-three pruning."""
    singles = sum(1 << x for x in (*f, *g))
    available = ((1 << 32) - 1) ^ singles
    sites = {}
    for x in WORDS:
        sites[x] = sum(1 << (x ^ (1 << j)) for j in range(5))
    needs = set()
    forbidden = []
    for x in f:
        for y in g:
            box = interval(x, y)
            if (x ^ y).bit_count() == 3:
                # All six interior vertices are adjacent to one endpoint.
                # Each color needs a doubleton, adjacent to its own endpoint.
                needs.update((sites[x] & box, sites[y] & box))
            elif (box & singles).bit_count() == 2:
                forbidden.append(box & available)
    # A doubleton is forced to the color of every singleton with which
    # it alone occupies their interval. Detect incompatible demands.
    links = {
        1 << z: [
            tuple(
                interval(x, z) & available & ~(1 << z)
                for x in color
                if interval(x, z) & singles == 1 << x
            )
            for color in (f, g)
        ]
        for z in ids(available)
    }
    tests = tuple(profile_tests(f, g))
    for d in candidates(available, sorted(needs), limit):
        if not matched(tests, d) or any(not box & d for box in forbidden):
            continue
        rest = d
        while rest:
            z = rest & -rest
            red, blue = links[z]
            if any(not d & box for box in red) and any(not d & box for box in blue):
                break
            rest ^= z
        else:
            yield d


@lru_cache(maxsize=65536)
def best_two(rows):
    return max(last(rows & c) + last(rows & ~c) for c in TESTS)


def forced(rows):
    return tuple(best_two(rows & c) + best_two(rows & ~c) for c in TESTS)


def census(bound=25, *, progress=False):
    totals = defaultdict(Counter)
    pairs = 0
    for f in changes():
        for g in unchanged(f):
            pairs += 1
            size = len(f) + len(g)
            if size > bound:
                continue
            left = sum(1 << (x + 32 * (s > 0)) for x, s in f.items())
            right = sum(1 << (x + 32 * (s < 0)) for x, s in f.items())
            shared = sum(1 << (x + 32 * (s > 0)) for x, s in g.items())
            for d in admissible(f, g, (bound - size) // 2):
                n = size + 2 * d.bit_count()
                fixed = shared | d | (d << 32)
                a, b = forced(left | fixed), forced(right | fixed)
                common = max(x + y for x, y in zip(a, b, strict=True))
                totals[n]["profiles"] += 1
                totals[n]["different_forced"] += a != b
                totals[n]["gaps"] += max(a) != max(b)
                totals[n]["disjoint"] += common != max(a) + max(b)
                check(common == max(a) + max(b), f"disjoint below 26 at {n}, {f}, {g}, {d}")
                check(n >= 22 or max(a) == max(b), f"smaller gap at {n}, {f}, {g}, {d}")
            if progress:
                print("Signed pair", pairs, "completed", file=sys.stderr, flush=True)
    return {
        "through": bound,
        "signed_pairs": pairs,
        "by_population": {str(n): dict(totals[n]) for n in sorted(totals)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--census", action="store_true", help="enumerate all smaller populations")
    args = p.parse_args()
    result = {"prescribed": prescribed(), "witness": witness()}
    if args.census:
        result["census"] = census(progress=True)
    print(json.dumps(result, indent=2))
