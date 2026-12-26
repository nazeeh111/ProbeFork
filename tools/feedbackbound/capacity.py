"""Attain the exact gain C−M at the minimum width in the full-capacity range."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
import json
from pathlib import Path

from probefork.core import Table
from probefork.feedback import FeedbackOracle


def _bits(value, width):
    return tuple((value >> j) & 1 for j in range(width))


def _table(rows):
    return Table(
        len(rows),
        tuple(sum(x << i for i, x in enumerate(column)) for column in zip(*rows, strict=True)),
    )


def width(k: int, w: int, n: int) -> int:
    """Minimum width attaining C−M = w·2^k, or reject an impossible population."""
    if (
        any(type(x) is not int for x in (k, w, n))
        or k < 0
        or w < 1
        or n < 1
        or k >= n.bit_length()
        or n < (w + 3) << k
    ):
        raise ValueError("require k>=0, w>=1 and n>=(w+3)*2^k")
    block = w << k
    return k + 1 + max(2, ((n - block - 1) // block).bit_length())


def _share(mass, rank, cap):
    return min(cap, max(0, mass - rank * cap))


def _aliases(p, w, extra):
    payload = (
        ((1, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
        ((1, 1, 0), (1, 0, 1), (0, 0, 0), (0, 0, 1)),
    )
    side = payload[p]
    return [side[0]] * w + list(side[1:]) + [side[-1]] * extra


def _middle(p, w, n, length, context):
    # Integer codes x + 2q + 4r. Only the final code depends on the setting.
    if n <= 4 * w * length:
        surplus = n - (2 * w + 2) * length
        d = min(w, 1 + surplus // length)
        mass = 1 + _share(surplus - (d - 1) * length, context, w - 1)
        base = [0] * mass + [3, 5] * w
    else:
        d = w
        extra = n - 4 * w * length
        half = length // 2
        rank = context // 2 + (1 - p) * half
        # Add code 1 in odd-parity contexts before any even-parity contexts.
        if p == 0 and extra <= half * w:
            base = [0, 1, 7] * w
        else:
            base = [0, 3, 5] * w + [1] * _share(extra, rank, w)
    for arm in (0, 1):
        coded = base + [2 << (p ^ arm)] * d
        yield [_bits(value, 3) for value in coded]


def _large(p, w, n, length, context):
    # t is the number of payload classes in a maximally occupied context.
    block = length * w
    t = (n - 1) // block
    d = (t - 1).bit_length()
    a, b = t // 2, (t - 1) // 2
    high = (1 << (d - 1)) - 1
    low_group = (*range(a - 1), high)
    high_group = (*range(1, b), high)
    base = [(0, 0, 0)]
    base.extend((1, 0, z) for z in low_group)
    base.extend((1, 1, z) for z in high_group)
    # The zero label is unoccupied in the high group. Without a complete
    # context it agrees with a base word of the other parity.
    payload = base * w + [(1, 1, 0)] * _share(n - t * block, context, w)
    return [(q ^ p, r ^ p) + _bits(z, d - 1) for q, r, z in payload]


def pair(k: int, w: int, n: int, *, limit: int = 4096) -> tuple[Table, Table]:
    """A pair with n names and largest class w in each setting.

    Labeled laws match through k and C−M = w·2^k at k+1 purchases.
    At k≥1 only column zero is replaced. Values are pooled.
    """
    if type(limit) is not int or type(n) is not int or n > limit:
        raise ValueError("require integer n <= limit")
    width(k, w, n)
    length = 1 << k
    left, right = [], []
    for c in range(length):
        context = _bits(c, k)
        p = c.bit_count() & 1
        if n <= (2 * w + 2) * length:
            extra = _share(n - (w + 3) * length, c, w - 1)
            a, b = _aliases(p, w, extra), _aliases(1 - p, w, extra)
        elif n <= 5 * w * length:
            a, b = _middle(p, w, n, length, c)
        else:
            a = _large(p, w, n, length, c)
            b = [(y, x, *other) for x, y, *other in a]
        left.extend(context + word for word in a)
        right.extend(context + word for word in b)
    if k:
        # Projection away from any one context bit agrees at every word.
        # Keep coincident complete words, then pair the residual names by
        # their ordinary readings. The only possible change is at bit zero.
        residual = Counter(right)
        aligned = []
        for word in left:
            if residual[word] > 0:
                aligned.append(word)
                residual[word] -= 1
            else:
                aligned.append((1 - word[0], *word[1:]))
        if Counter(aligned) != Counter(right):
            raise ValueError("one-column alignment failed")
        right = aligned
    return _table(left), _table(right)


def _require(ok, *reason):
    if not ok:
        raise ValueError(reason)


def _audit_histories(rows, k, w):
    """All prefix laws, all final masks and the public context-first strategy."""
    width = len(rows[0][0])
    for length in range(k + 1):
        for design in combinations(range(width), length):
            arms = []
            for words in rows:
                cells = defaultdict(list)
                for word in words:
                    cells[tuple(word[j] for j in design)].append(word)
                arms.append(cells)
            _require(arms[0].keys() == arms[1].keys(), design, "unmatched histories")
            for bits in arms[0]:
                a, b = (t[bits] for t in arms)
                _require(len(a) == len(b), design, bits, "labeled counts")
                if length < k:
                    continue
                forecasts = [tuple(sum(col) for col in zip(*cell, strict=True)) for cell in (a, b)]
                mask = [tuple(0 < z < len(a) for z in counts) for counts in forecasts]
                _require(mask[0] == mask[1], design, bits, "different informative masks")
                if design == tuple(range(k)):
                    _require(forecasts[0] != forecasts[1], bits, "setting undisclosed")
                    for cell in (a, b):
                        score = max(_split_score(cell, j) for j in range(k, width))
                        _require(score == w, bits, "context policy")


def _split_score(cell, j):
    groups = [[v for v in cell if v[j] == d] for d in (0, 1)]
    return sum(len(g) for g in groups if len(set(g)) == 1)


def _common(rows, k):
    """Independent optimization over shared trees using full word tuples."""

    def credit(cell):
        return len(cell) if len(set(cell)) == 1 else 0

    @cache
    def best(left, right, available, budget):
        score = credit(left) + credit(right)
        if not budget or score == len(left) + len(right):
            return score
        for j in available:
            rest = tuple(t for t in available if t != j)
            total = 0
            for bit in (0, 1):
                a, b = (tuple(x for x in cell if x[j] == bit) for cell in (left, right))
                if a or b:
                    total += best(a, b, rest, budget - 1)
            score = max(score, total)
        return score

    result = best(*rows, tuple(range(len(rows[0][0]))), k + 1)
    best.cache_clear()
    return result


def verify(k, w, n):
    tables = pair(k, w, n)
    _require(tables[0].m == tables[1].m == width(k, w, n), k, w, n, "width")
    m = tables[0].m
    # Check the width criterion directly, without using logarithms.
    _require(m >= k + 3 and n <= (w << k) * (1 + (1 << (m - k - 1))), "capacity")
    _require(m == k + 3 or n > (w << k) * (1 + (1 << (m - k - 2))), "minimum width")
    if k:
        a, b = tables
        _require(
            a.columns[1:] == b.columns[1:] and a.columns[0] != b.columns[0],
            k,
            w,
            n,
            "single replacement",
        )
    rows = [t.rows() for t in tables]
    for cell in rows:
        _require(len(cell) == n and max(Counter(cell).values()) == w, k, w, n, "sizes")
    _audit_histories(rows, k, w)
    v = w << k
    _require(_common(rows, k) == v, k, w, n, "independent raw tree")
    solver = FeedbackOracle(*tables, classes=True)
    views = ("raw", "mask", "counts", "known")
    totals = [solver.value(k + 1, kind).solved for kind in views]
    _require(totals == [v, v, 2 * v, 2 * v], k, w, n, totals)
    changed = [j for j in range(m) if tables[0].columns[j] != tables[1].columns[j]]
    return dict(k=k, W=w, N=n, tests=m, changed=changed, **dict(zip(views, totals, strict=True)))


def population_grid():
    for k in range(4):
        length = 1 << k
        for w in (1, 2, 5):
            low = (w + 3) * length
            masses = (
                low,
                (2 * w + 2) * length,
                4 * w * length,
                4 * w * length + w * (length // 2),
                5 * w * length,
                9 * w * length,
            )
            for n in sorted({v + j for v in masses for j in (-1, 0, 1) if v + j >= low}):
                yield k, w, n


def run():
    results = [verify(k, w, n) for k, w, n in population_grid()]
    # A new indicator for a single extra name can destroy the entire gain.
    a, b = pair(1, 1, 8)
    wrong = [_table([word + (0,) for word in t.rows()] + [(0, 0, 0, 1, 1)]) for t in (a, b)]
    fail = FeedbackOracle(*wrong)
    totals = [fail.value(2, v).solved for v in ("raw", "mask", "counts", "known")]
    _require(totals == [4] * 4, "naive padding negative control")
    return {"cases": results, "naive_nine": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, nargs=3, metavar=("ORDER", "W", "N"))
    group.add_argument("--print", action="store_true", help="emit all finite checks in JSON")
    args = parser.parse_args()
    if args.case is not None:
        print(json.dumps(verify(*args.case), sort_keys=True))
        return
    report = run()
    if args.print:
        print(json.dumps(report, sort_keys=True, indent=2))
    else:
        baseline = json.loads(Path(__file__).with_name("capacity.json").read_text())
        _require(report == baseline, "finite measurements changed")
        print(f"Verified {len(report['cases'])} populations and the failed padding rule.")


if __name__ == "__main__":
    main()
