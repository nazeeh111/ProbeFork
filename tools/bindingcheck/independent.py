"""Independent audit. Read only the literal column masks and archived values.
Compute profiles and histograms by candidate groups, fixed flags by competitor
differences, direct cost and reward by row tuples, all-depth upper bounds by
a homogeneous coefficient plus the d=3 intercept. No checker imports.
"""

from ast import parse, Assign, literal_eval
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from pathlib import Path
import json

files = Path("tools/bindingcheck")
seeds = next(
    literal_eval(q.value)
    for q in parse((files / "__init__.py").read_bytes()).body
    if isinstance(q, Assign) and q.targets[0].id == "SEEDS"
)
receipt = json.loads((files / "verified.json").read_text())


def unpack(example):
    n, cols = seeds[example]
    data = tuple(zip(*(tuple(int(x) for x in f"{mask:0{n}b}"[::-1]) for mask in cols), strict=True))
    return tuple(tuple(r[:-2] + (r[end],) for r in data) for end in (-2, -1))


def build(rows, d, coded):
    out = []
    for tags in product((0, 1), repeat=d):
        for r in rows:
            out.append(r[:-1] + tags + (0,) * (d * coded) + ((r[-1] + sum(tags)) % 2,))
    if coded:
        for code in product((0, 1), repeat=d):
            if not any(code):
                continue
            for u in (0, 1):
                out.append(
                    (u, 1 - u, 0, 1, 1, 1) + (1,) * (len(rows[0]) - 7) + (0,) * d + code + (1,)
                )
    return tuple(out)


def group(rows, coords):
    ans = defaultdict(list)
    for i, row in enumerate(rows):
        ans[tuple(row[c] for c in coords)].append(i)
    return ans


def verify_identical(a, b, h, level):
    assert len(a) == len(b) == len(set(a)) == len(set(b))
    m = len(a[0])
    assert {tuple(i for i in range(m) if left[i] != r[i]) for left, r in zip(a, b)} == {(), (m - 1,)}
    masks = [s for size in range(m + 1) for s in combinations(range(m), size)]
    aa, bb = [[tuple(r) for r in rows] for rows in (a, b)]
    wins = [[set() for _ in a] for _ in range(2)]
    for J in masks:
        sizes = []
        for t, rows in enumerate((aa, bb)):
            c = group(rows, J)
            sizes.append(Counter({k: len(v) for k, v in c.items()}))
            for cell in c.values():
                if len(cell) == 1:
                    wins[t][cell[0]].add(J)
        if len(J) < h:
            assert sizes[0] == sizes[1]
        assert sorted(sizes[0].values()) == sorted(sizes[1].values())
    assert wins[0] == wins[1]
    common = [True] * 3
    ids = list(map(frozenset, wins[0]))
    affordable = [frozenset(J for J in flag if len(J) <= h) for flag in ids]
    for S in masks:
        if len(S) > h - 2:
            break
        local = [
            frozenset(J for J in flag if len(J) == h and set(J) >= set(S)) for flag in affordable
        ]
        for q, flags in enumerate((local, affordable, ids)):
            hist = [
                Counter((tuple(row[t] for t in S), flag) for row, flag in zip(rows, flags))
                for rows in (aa, bb)
            ]
            common[q] &= hist[0] == hist[1]
    assert common == [level >= i for i in (2, 3, 4)], (common, level)
    return len(masks), len(set(ids))


def best_with_cost(rows, h):
    tests = tuple(range(len(rows[0])))

    def ask(cell, n, j):
        choices = [best(tuple(x for x in cell if x[j] == c), n - 1) for c in (0, 1)]
        return sum(a for a, _ in choices), sum(b for _, b in choices) - len(cell)

    @cache
    def best(cell, n):
        if len(cell) <= 1:
            return len(cell), 0
        if n == 0:
            return 0, 0
        return max([(0, 0)] + [ask(cell, n, j) for j in tests if len(set(x[j] for x in cell)) == 2])

    out = [ask(rows, h, j) for j in tests]
    v = best(rows, h)
    best.cache_clear()
    return v, out


def weighted_bound(rows):
    # On d >= 3 cores, bound each first policy by separate maxima of
    # its d=3 performance and a mass-normalized large-d upper bound.
    m = len(rows[0]) - 1
    site = ((0, 1, 0, 1, 1, 1) + (1,) * (m - 6), (1, 0, 0, 1, 1, 1) + (1,) * (m - 6))

    @cache
    def pure(core, j):
        return best_with_cost(core, 3 - j)[0][0] if core and j < 3 else int(len(core) == 1)

    def bound(large, opening):
        @cache
        def subtree(core, sites, j, t):
            copies = 8 >> t
            slots = copies << (3 - j)
            if not sites:
                q = pure(core, j)
                return q * copies
            names = len(sites) * (7 + large)
            if j == 3 or t == 3:
                if not large:
                    assert names + copies * len(core) != slots
                return slots - 1 + large

            def pick(action):
                if action == m:
                    return subtree(core, sites, j, t + 1) + subtree(core, (), j, t + 1)
                if action == m + 1:
                    return min(names, slots - (not large and bool(core)))
                parts = [
                    [tuple(r for r in rows if r[action] == b) for rows in (core, sites)]
                    for b in (0, 1)
                ]
                if any(not any(p) for p in parts):
                    return 0
                return sum(subtree(x, y, j + 1, t) for x, y in parts)

            if j + t == 0:
                return pick(opening)
            return max(map(pick, range(m + 2)))

        ans = subtree(rows, site, 0, 0)
        subtree.cache_clear()
        return ans

    return [[bound(t, j) for t in (False, True)] for j in range(m + 2)]


def signed_check(a, b):
    # Determine all signed maps permitted by marginals, then visit every
    # possible pairwise contingency table. Existence of any map is exact.
    m = len(a[0])
    take = tuple(range(m))
    n = len(a)
    ones = [sum(x[j] for x in b) for j in take]

    def match(j):
        for i in take:
            count = sum(r[i] for r in a)
            if count == ones[j]:
                yield i, 0
            if n - count == ones[j]:
                yield i, 1

    cuts = {j: tuple(match(j)) for j in take}
    dest = sorted(take, key=lambda j: len(cuts[j]))
    target = set(b)

    def extend(v):
        if len(v) == m:
            return all(tuple(r[v[j][0]] ^ v[j][1] for j in take) in target for r in a)
        j = dest[len(v)]
        for i, p in cuts[j]:
            if any(i == k for k, q in v.values()):
                continue
            if any(
                sum((r[i] ^ p) * (r[k] ^ q) for r in a) != sum(r[j] * r[other] for r in b)
                for other, (k, q) in v.items()
            ):
                continue
            if extend(dict(list(v.items()) + [(j, (i, p))])):
                return True
        return False

    return extend({})


def main():
    checks = []
    for name in sorted(seeds):
        base = unpack(name)
        level = 2 if name == "marginal6" else 3 if name.endswith("6") else 4
        stages = [(0, False), (1, False)]
        if name in ("opening7", "pinned8"):
            stages += [(1, True), (2, True)]
            affine = {arm: weighted_bound(rows) for arm, rows in zip("AB", base)}
            assert affine == receipt["affine_bounds"][name], (name, affine)
        for d, coded in stages:
            pair = [build(rows, d, coded) for rows in base]
            archive = (
                receipt["seeds"][name]
                if d == 0
                else receipt["codes" if coded else "plain"][name + "-" + str(d)]
            )
            total, unique = verify_identical(*pair, 3 + d, level)
            signed = signed_check(*pair)
            if name == "pinned8":
                assert not signed
            if name == "opening7":
                assert signed
            for arm, rows in zip("AB", pair):
                (score, cost), forced = best_with_cost(rows, 3 + d)
                assert archive[arm]["success"] == score and archive[arm]["purchases"] == -cost
                assert archive[arm]["forced"] == [n for n, c in forced]
            print(
                name,
                d,
                int(coded),
                total,
                unique,
                signed,
                archive["A"]["success"],
                archive["B"]["success"],
                flush=True,
            )
            checks.append((name, d, coded))
    print(len(checks), "seed/lift pairs agreed in every claimed projection, opening and total cost")


if __name__ == "__main__":
    main()
