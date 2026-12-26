"""A triple of settings needs distinctions that no single pair requires."""

from __future__ import annotations

from fractions import Fraction
from functools import cache
from itertools import combinations

from .partitions import Family, TASKS
from .tables import axes, grid, require, summarize
from .trees import counts, optimum, positions

SETS = axes(4, 2)
FULL = (1 << len(SETS)) - 1


def panel(h, even):
    """One-hot label registered beside h-1 context bits.

    Name order is common to all settings. The last context bit alone
    changes. Each context has exactly two compatible names.
    """
    high = 1 << (h - 2)
    return tuple(
        (2 * high << j) + x + high * ((x.bit_count() + int(j not in even)) % 2)
        for j in range(4)
        for x in range(high)
    )


def pooled(tables, h, subset):
    """Raw history only for decisions. The reader knows the setting."""
    m = h + 3
    tests = [tuple(counts(t, j) for j in range(m)) for t in tables]
    eligible = tuple(positions(subset))

    @cache
    def value(live, asked):
        if asked.bit_count() == h:
            return sum(mask.bit_count() == 1 for mask in live)
        best = 0
        for j in range(m):
            if asked >> j & 1:
                continue
            ones = tuple(v & tests[i][j] for i, v in zip(eligible, live, strict=True))
            zero = tuple(a ^ b for a, b in zip(live, ones, strict=True))
            more = asked | (1 << j)
            candidate = value(zero, more) + value(ones, more)
            best = max(best, candidate)
        return best

    return value(((1 << (1 << h)) - 1,) * len(eligible), 0)


def analytic(subset, h):
    freq = [sum(j in SETS[i] for i in positions(subset)) for j in range(4)]
    return (subset.bit_count() + max(freq) - min(freq)) << (h - 1)


def selected(label):
    return sum(1 << i for i, s in enumerate(SETS) if label in s)


def all_reports(tables, h):
    """Verify every labeled (h-1)-table and projected winner count."""
    m = h + 3
    for js in combinations(range(m), h - 1):
        require(len({grid(t, js) for t in tables}) == 1, "short counts")
    variable = []
    for js in combinations(range(m), h):
        reports, full = set(), set()
        for words in tables:
            cells = grid(words, js)
            winners = [i for i, n in enumerate(cells) if n == 1]
            reports.add(tuple(grid(winners, axes) for axes in combinations(range(h), h - 2)))
            full.add(cells)
        require(len(reports) == 1, "winner report")
        if len(full) != 1:
            require(len(full) == 2 and js[:-1] == tuple(range(h - 1)), "field")
            variable.append(js[-1])
    require(variable == list(range(h - 1, m)), "variable fields")
    for i, j in combinations(range(len(tables)), 2):
        flips = {a ^ b for a, b in zip(tables[i], tables[j], strict=True)}
        require(flips.issubset({0, 1 << (h - 2)}), "one changed test")
    for t in tables:
        require(len(t) == len(set(t)) == 1 << h, "names")


def score(h):
    tables = tuple(panel(h, even) for even in SETS)
    all_reports(tables, h)
    # All central single-bit splits, every local split, and a two-bit code.
    scores = {s: pooled(tables, h, s) for s in range(FULL + 1)}
    require(scores == {s: analytic(s, h) for s in scores}, "pooled formula", h)
    mass = 6 << h
    one = max(scores[s] + scores[FULL ^ s] for s in scores)
    a, b = selected(0), selected(1)
    local = scores[a] + scores[FULL ^ a]
    two = sum(scores[x & y] for x in (a, FULL ^ a) for y in (b, FULL ^ b))
    require(2 * scores[FULL] == mass and one == local == 5 << h and two == mass, "code values")
    return {
        "budget": h,
        "width": h + 3,
        "names": 1 << h,
        "common_values": list(scores.values()),
        "rates": [str(Fraction(v, mass)) for v in (scores[FULL], one, local, two)],
    }


def audit(engine):
    tables = tuple(sorted(tuple(sorted(panel(3, s))) for s in SETS))
    for r in (0, 1):
        require(engine.solve(summarize(6, r, tables[0])) == tables, "full report")
    family = Family(6, tables)
    prices = [family.solve(task)["bits"] for task in TASKS]
    require(prices == [0, 0, 0, 2, 2], "six-setting prices")
    opts = [optimum(6, words) for words in tables]
    require(len({v.forced for v in opts}) == 1, "opening values")
    require({v.trees.bit_count() for v in opts} == {32}, "ties")
    half = selected(0)
    counts_by_half = []
    for group in (half, FULL ^ half):
        triple = tuple(tuple(sorted(panel(3, SETS[i]))) for i in positions(group))
        one = Family(6, triple)
        require(one.solve("joint")["bits"] == 1, "three-way split")
        sizes = []
        for pair in combinations(triple, 2):
            two = Family(6, pair)
            require(two.solve("joint")["bits"] == 0, "pair needs communication")
            a, b = two.targets
            sizes.append((a.trees & b.trees).bit_count())
        counts_by_half.append(sizes)
    return {
        "even_labels": [list(s) for s in SETS],
        "supports": [list(t) for t in tables],
        "prices": dict(zip(TASKS, prices, strict=True)),
        "forced": [[v, -neg] for v, neg in opts[0].forced],
        "joint_trees_after_one_bit_per_pair": counts_by_half,
        "orders": [score(h) for h in range(3, 6)],
    }
