"""Row-level audit without the generator, optimizer or coverage implementation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache

# Number of rows, budget, old columns followed by the two alternatives and a control.
CASES = {
    "same-rows": (22, 3, (3095754, 3395340, 3944448, 4178160, 4194048, 3844774, 3839321, 65520)),
    "same-rows-seven": (
        22,
        3,
        (4190208, 130, 2748330, 4016830, 82050, 1445698, 3251312, 2566437, 44860),
    ),
    "same-rows-wide": (
        22,
        3,
        (4067264, 4190208, 2750, 2744490, 4018050, 65, 1490813, 3251442, 2566567, 126780),
    ),
    "same-rows-narrow": (22, 4, (4067264, 4190208, 130, 4059050, 2706110, 3251312, 2566437, 44860)),
    "first-six": (
        32,
        3,
        (
            3016503274,
            3274752780,
            4231990320,
            4290777024,
            4294963200,
            3937053334,
            3932509545,
            16764865,
        ),
    ),
    "other-six": (
        26,
        3,
        (28462622, 66867096, 62944224, 33586176, 67076096, 53160789, 15160525, 114174),
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ids(mask):
    while mask:
        one = mask & -mask
        yield one.bit_length() - 1
        mask ^= one


def pack(n, cols):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(n))


def groups(rows, subset):
    by_word = {}
    for i, w in enumerate(rows):
        key = w & subset
        by_word[key] = by_word.get(key, 0) | (1 << i)
    return by_word


def flags(rows, subset):
    blocks = groups(rows, subset)
    return sum(mask for mask in blocks.values() if mask.bit_count() == 1)


def inspect(n, cols, order, budget):
    m = len(cols) - 2
    full = (1 << n) - 1
    old = (1 << (m - 1)) - 1
    check(all(type(c) is int and 0 < c < full for c in cols), "outside population")
    for end in cols[-3:]:
        check(len({min(c, c ^ full) for c in (*cols[:-3], end)}) == m, "constant or repeated test")
    a, b, control = [pack(n, (*cols[:-3], c)) for c in cols[-3:]]
    check(len(set(a)) == len(set(b)) == n, "unresolved upgrade")
    before = groups(a, old)
    check(
        len(before) < n and set(before.values()) == set(groups(control, 2 * old + 1).values()),
        "control or old partition",
    )
    check(
        cols[-1].bit_count() == cols[-2].bit_count() == cols[-3].bit_count(), "marginal imbalance"
    )
    changed = cols[-3] ^ cols[-2]
    singles = flags(a, old)
    check(0 < (changed & singles).bit_count() < singles.bit_count(), "trivial change")
    fixed = 0
    possible = 0
    mixed = 0
    first = m + 1
    changed_next = []
    fixed_sets = []
    for subset in range(1 << m):
        x, y = groups(a, subset), groups(b, subset)
        frequencies = [{z: cell.bit_count() for z, cell in group.items()} for group in (x, y)]
        if frequencies[0] != frequencies[1]:
            first = min(first, subset.bit_count())
            if subset.bit_count() == order + 1:
                changed_next.append(list(ids(subset)))
        check(
            Counter(frequencies[0].values()) == Counter(frequencies[1].values()),
            f"profile {subset}",
        )
        u, v = [sum(mask for mask in g.values() if mask.bit_count() == 1) for g in (x, y)]
        check(u == v, f"row flags {subset}")
        if subset.bit_count() <= budget:
            if u.bit_count() > fixed:
                fixed = u.bit_count()
                fixed_sets.clear()
            if u.bit_count() == fixed:
                fixed_sets.append(list(ids(subset)))
            possible |= u
        if subset <= old:
            for sub in x.values():
                if sub & changed and sub & ~changed:
                    mixed += 1
                    check(
                        (sub & changed & ~singles) and (sub & ~changed & ~singles),
                        f"mixed cell {subset}",
                    )
    check(first == order + 1, "matching order")
    return {
        "n": n,
        "width": m,
        "budget": budget,
        "first_difference": first,
        "changed_next": changed_next,
        "batches": 1 << m,
        "old_classes": len(before),
        "mixed": mixed,
        "fixed": fixed,
        "fixed_sets": fixed_sets,
        "possible": list(ids(possible)),
    }


class Independent:
    """Enumerate every attainable solved-row mask, including early stops.

    All terminal values are the result of an exact interpreter. Asking a
    nonsplitting question can be omitted without changing a mask.
    """

    def __init__(self, n, columns):
        self.n = n
        self.cols = tuple(columns)
        self.words = pack(n, self.cols)
        self.full = (1 << n) - 1
        self.classes = frozenset(groups(self.words, (1 << len(columns)) - 1).values())
        self.masks = cache(self._masks)
        self.best = cache(self._best)

    def leaf(self, state):
        return state in self.classes

    def parts(self, state):
        for c in self.cols:
            one = c & state
            if one and one != state:
                yield one, state ^ one

    def _masks(self, state, h):
        if self.leaf(state):
            return frozenset({state})
        out = {0}
        if h:
            for x, y in self.parts(state):
                out.update(a | b for a in self.masks(x, h - 1) for b in self.masks(y, h - 1))
        return frozenset(out)

    def _best(self, state, h):
        if self.leaf(state):
            return state.bit_count()
        if not h:
            return 0
        return max(self.best(x, h - 1) + self.best(y, h - 1) for x, y in self.parts(state))

    def forced(self, budget):
        return [sum(self.best(s, budget - 1) for s in (c, c ^ self.full) if s) for c in self.cols]

    def report(self, budget, state=None):
        state = self.full if state is None else state
        masks = self.masks(state, budget)
        top = max(v.bit_count() for v in masks)
        check(top == self.best(state, budget), "mask and scalar optima differ")
        winners = sorted(v for v in masks if v.bit_count() == top)
        distance = {}
        for subset in range(1 << len(self.cols)):
            h = subset.bit_count()
            if h <= budget:
                for cell in groups(self.words, subset).values():
                    live = cell & state
                    if live in self.classes:
                        for i in ids(live):
                            distance[i] = min(distance.get(i, h), h)
        entries = []

        def price(row, required):
            return min(
                (top - v.bit_count() for v in masks if bool(v & (1 << row)) == required),
                default=None,
            )

        for i in ids(state):
            solve, miss = price(i, True), price(i, False)
            check((solve is None) == (i not in distance), "reachability mismatch")
            kind = (
                "impossible"
                if solve is None
                else "costly"
                if solve
                else "optional"
                if miss == 0
                else "mandatory"
            )
            entries.append(
                {
                    "row": i,
                    "status": kind,
                    "solve_loss": solve,
                    "miss_loss": miss,
                    "minimum_tests": distance.get(i),
                }
            )
        return {"optimum": top, "rows": entries, "attainable": len(masks), "optimal_masks": winners}


def audit(n, budget, columns):
    result = inspect(n, columns, 2, budget)
    for name, col in zip(("left", "right"), columns[-3:-1], strict=True):
        algo = Independent(n, (*columns[:-3], col))
        report = algo.report(budget)
        check(
            [r["row"] for r in report["rows"] if r["minimum_tests"] is not None]
            == result["possible"],
            "fixed union",
        )
        report["forced"] = algo.forced(budget)
        report["values"] = [algo.best(algo.full, h) for h in range(budget + 1)]
        result[name] = report
    check(result["left"]["values"][:-1] == result["right"]["values"][:-1], "earlier gap")
    check(result["left"]["optimum"] != result["right"]["optimum"], "missing adaptive gap")
    return result


def all_cases():
    return {name: audit(*data) for name, data in CASES.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    output = {
        name: audit(*data) for name, data in CASES.items() if not args.case or args.case == name
    }
    print(json.dumps(output, indent=2))
