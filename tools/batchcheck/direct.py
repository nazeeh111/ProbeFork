"""Rebuild every batch histogram and optimize using literal subsets of named words."""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from random import Random
from pathlib import Path
from fractions import Fraction
import gzip
import json
from probefork import Table, BatchMargins, BatchDecoder
from probefork.realize import seed

OUT = Path(__file__).resolve().parent


def words(masks, n):
    return tuple(
        sum(((c >> i) & 1) << j for j, c in enumerate(masks)) for i in range(n)
    )


def catalog():
    p = OUT.parents[1] / "probefork/data"
    with gzip.open(p / "strict.tsv.gz", "rb") as f:
        for line in f:
            n, w, a, b = map(int, line.split())
            assert n == a.bit_count() == b.bit_count()
            yield (
                "five",
                w,
                5,
                [tuple(i for i in range(32) if arm >> i & 1) for arm in (a, b)],
            )
    with gzip.open(p / "named.tsv.gz", "rb") as f:
        for line in f:
            n, w, *cols = map(int, line.split())
            yield ("six", w, 6, [words(cols[:5] + [k], n) for k in (cols[5], cols[6])])
    for key in ("different-starts", "fixed-value", "fixed-opening"):
        arms = seed(key)
        yield (key, 1, arms[0].m, [words(arm.columns, arm.n) for arm in arms])


def projections(data, axes):
    M = 1 << len(axes)
    out = [0] * M
    for word in data:
        out[sum(((word >> i) & 1) << j for j, i in enumerate(axes))] += 1
    return tuple(out)


def audit(m, h, data):
    cols = tuple(sum(((v >> j) & 1) << i for i, v in enumerate(data)) for j in range(m))
    assert len(data) == len(set(data))
    out, bits = BatchMargins.collect(Table(len(data), cols), h)
    # Independent construction of all reported numbers from explicit names.
    tests = tuple(range(m))
    faces = tuple(projections(data, j) for j in combinations(tests, h - 1))
    assert faces == out.faces
    reports, clarification = [], []
    for batch in combinations(tests, h):
        dense = projections(data, batch)
        winners = [i for i, n in enumerate(dense) if n == 1]
        per = tuple(
            projections(winners, tuple(i for i in range(h) if i not in pair))
            for pair in combinations(range(h), 2)
        )
        reports.append(per)
        if not winners:
            continue
        # Start at the true table. Walk every integral shift in either
        # direction up to the literal capacity of the remaining positions.
        bound = 1 << (m - h)
        shifts = []
        for delta in range(-bound, bound + 1):
            shifted = tuple(
                n + delta * (-1) ** i.bit_count() for i, n in enumerate(dense)
            )
            if min(shifted) < 0 or max(shifted) > bound:
                continue
            matched = [i for i, n in enumerate(shifted) if n == 1]
            if len(matched) == len(winners) and all(
                projections(matched, tuple(i for i in range(h) if i not in pair))
                == face
                for pair, face in zip(combinations(range(h), 2), per, strict=True)
            ):
                shifts.append(delta)
        assert 0 in shifts and len(shifts) <= 2
        if len(shifts) == 2 and m != h:
            clarification.append(shifts.index(0))
    assert tuple(clarification) == bits
    info = BatchMargins(m, h, faces, tuple(reports), h - 2)
    assert info == out
    machine = BatchDecoder(info)
    p = machine.policy(bits)
    lo, hi = machine.bounds()

    @cache
    def solve(rows, left):
        if len(rows) < 2:
            return len(rows), 0
        best = (0, 0)
        if m - len(left) < h:
            for choice in left:
                best = max(best, take(rows, left, choice))
        return best

    def take(rows, left, choice):
        other = tuple(x for x in left if x != choice)
        arm0 = solve(tuple(v for v in rows if not (v >> choice) & 1), other)
        arm1 = solve(tuple(v for v in rows if (v >> choice) & 1), other)
        return arm0[0] + arm1[0], arm0[1] + arm1[1] - len(rows)

    def val(v):
        return v.solved, v.neg_cost

    tally = 0
    if h == 3:
        selected = tuple(j for ntests in range(h) for j in combinations(tests, ntests))
    else:
        selected = [()] + [tuple(range(k)) for k in range(1, h)]
    for measured in selected:
        left = tuple(t for t in tests if t not in measured)
        groups = defaultdict(list)
        for v in data:
            groups[tuple((i, (v >> i) & 1) for i in reversed(measured))].append(v)
        for history, names in groups.items():
            rows = tuple(names)
            tally += 1
            v = solve(rows, left)
            assert val(p.value(history)) == v
            q = {test: take(rows, left, test) for test in left}
            assert q == {j: val(z) for j, z in p.q(history).items()}
            assert p.choose(history) == next((j for j in left if q[j] == v), None)
            if not history:
                assert all(val(lo[j]) <= q[j] <= val(hi[j]) for j in q)
    actions = tuple(take(data, tests, j)[0] for j in tests)
    solve.cache_clear()
    return (
        tally,
        info,
        bits,
        lo == hi,
        max(lo.values()) == max(hi.values()),
        max(lo.values()).solved == max(hi.values()).solved,
        actions,
    )


def run():
    totals = defaultdict(Counter)
    for i, (label, w, m, arms) in enumerate(catalog()):
        evt = totals[label]
        evt.update(representatives=1, pairs=w, arms=2 * w)
        pair = [audit(m, 3, z) for z in arms]
        for n, raw, bits, ac, va, sc, act in pair:
            evt.update(
                histories=n,
                orientation_bits=w * len(bits),
                exact_actions=w * ac,
                exact_value=w * va,
                exact_count=w * sc,
            )
            evt["bit_count_" + str(len(bits))] += w
        if pair[0][1] == pair[1][1]:
            assert pair[0][2] != pair[1][2]
            assert pair[0][-1] != pair[1][-1]
            evt.update(indistinguishable=w, identical_representatives=1)
        if i % 500 == 0:
            print(label, i, flush=True)
    local = {j: dict(v) for j, v in totals.items()}
    assert json.loads((OUT / "catalog.json").read_text()) == local
    print(
        "Exact catalog match with explicit readouts and exhaustive named recursion",
        flush=True,
    )
    print(sum(item["histories"] for item in totals.values()), "histories")
    for key in ("five", "six"):
        print(
            key,
            [
                (c, str(Fraction(totals[key][c], totals[key]["arms"])))
                for c in (
                    "orientation_bits",
                    "bit_count_0",
                    "exact_count",
                    "exact_value",
                )
            ],
            flush=True,
        )
    rng = Random(43317)
    for h in range(4, 8):
        m = h + 1
        total = 0
        for _ in range(10):
            size = rng.randrange(1, 2**m)
            total += audit(m, h, tuple(rng.sample(range(2**m), size)))[0]
        print(h, "random horizons, checks", total, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use Python with assertions enabled")
    run()
