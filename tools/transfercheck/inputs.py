"""Read named pairs as response words. Recompute symmetries and control values."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import permutations
from math import factorial

import numpy as np

from . import SIZES, WITNESS, require


def bits(mask):
    while mask:
        digit = mask & -mask
        yield digit.bit_length() - 1
        mask -= digit


def responses(n, columns):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(n))


@cache
def cuts(m):
    """The set of response words with a 1 at position j."""
    return tuple(sum(1 << w for w in range(1 << m) if (w >> j) & 1) for j in range(m))


def solve(support, m):
    """Maximize certification then minimize total purchases, permitting a stop."""
    columns = cuts(m)

    @cache
    def finish(s, budget):
        if s.bit_count() <= 1:
            return s.bit_count(), 0
        best = (0, 0)
        if budget:
            for c in columns:
                if 0 < s & c < s:
                    best = max(best, measure(s, c, budget))
        return best

    def measure(s, c, budget):
        a, b = finish(s & c, budget - 1), finish(s & ~c, budget - 1)
        return a[0] + b[0], a[1] + b[1] - s.bit_count()

    scores = [measure(support, c, 3) for c in columns]
    finish.cache_clear()
    return tuple(v for v, _ in scores), -max(scores)[1]


def fixed(arms, m):
    """A fixed plan certifies precisely the rows alone in their projection."""
    best = 0
    for plan in range(1 << m):
        counts = [Counter(w & plan for w in arm) for arm in arms]
        if plan.bit_count() <= 2:
            require(counts[0] == counts[1], f"labeled law changed at {plan}")
        require(sorted(counts[0].values()) == sorted(counts[1].values()), f"profile at {plan}")
        named = [
            {i for i, w in enumerate(arm) if cnt[w & plan] == 1}
            for arm, cnt in zip(arms, counts, strict=True)
        ]
        require(named[0] == named[1], f"fixed diagnoses differ at {plan}")
        if plan.bit_count() <= 3:
            best = max(best, len(named[0]))
    return best


@cache
def images():
    """All common relabelings of six tests fixing the changed position."""
    # Map each old word separately. Every test can flip independently.
    permuted = np.array(
        [
            [
                (w & 32) | sum(((w >> j) & 1) << k for k, j in enumerate(p))
                for p in permutations(range(5))
            ]
            for w in range(64)
        ],
        dtype=np.uint64,
    )
    indices = permuted[:, :, None] ^ np.arange(64, dtype=np.uint64)
    maps = (np.uint64(1) << indices).reshape(64, -1)
    require(maps.shape == (64, factorial(5) * 64), "missing symmetry operations")
    return maps


def orbit(arms):
    """Find a canonical unordered image and the full ordered orbit size."""
    a, b = [np.bitwise_or.reduce(images()[list(words)], axis=0) for words in arms]
    lesser, greater = np.minimum(a, b), np.maximum(a, b)
    first = lesser.min()
    second = greater[lesser == first].min()
    # One operation extends to two operations when either arm can be first.
    # Since the supports are distinct, exactly one extension attains (first, second).
    copies = int(((lesser == first) & (greater == second)).sum())
    size, rem = divmod(2 * len(a), copies)
    require(not rem, "nonintegral orbit size")
    return (int(first), int(second)), size


@dataclass(frozen=True)
class Pair:
    n: int
    weight: int
    menus: tuple
    words: tuple
    q: tuple
    cost: tuple
    fixed: int


def pair(n, columns, counts, *, weight=1, supports=None):
    m = len(columns) - 1
    require(
        m == (6 if n in SIZES else 7)
        and columns[-2] != columns[-1]
        and all(0 < c < (1 << n) - 1 for c in columns),
        "invalid test or replacement",
    )
    menus = tuple((*columns[:-2], last) for last in columns[-2:])
    arms = tuple(responses(n, cols) for cols in menus)
    require(all(len(set(w)) == n for w in arms), "repeated response")
    actual = tuple(sum(1 << w for w in rows) for rows in arms)
    if supports is not None:
        require(actual == supports and actual[0] != actual[1], "support masks do not match rows")
    q, cost = zip(*(solve(s, m) for s in actual), strict=True)
    require(q == counts, "prescribed opening counts differ from supplied vectors")
    a, b = q
    require(
        (m != 6 or max(a) == max(b))
        and max(i + j for i, j in zip(a, b, strict=True)) < max(a) + max(b),
        "wrong optimal openings or values",
    )
    return Pair(n, weight, menus, arms, q, cost, fixed(arms, m))


def six(path):
    records = {n: [] for n in SIZES}
    seen = set()
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        require(next(rows) == ["n", "weight", "x", "y", "columns", "qa", "qb"], "TSV schema")
        for line, row in enumerate(rows, 2):
            n, w, a, b = map(int, row[:4])
            columns, x, y = (tuple(map(int, raw.split(","))) for raw in row[4:])
            require(n in SIZES and w > 0, f"invalid size or weight on line {line}")
            sample = pair(n, columns, (x, y), weight=w, supports=(a, b))
            key, size = orbit(sample.words)
            require(size == w and key not in seen, f"wrong weight or repeated orbit on line {line}")
            seen.add(key)
            records[n].append(sample)
    require(all(records.values()), "missing size")
    return records


def seven():
    witness = json.loads(WITNESS.read_bytes())
    q = tuple(tuple(witness[k]["forced"]) for k in ("A", "B"))
    sample = pair(38, tuple(witness["columns"]), q)
    require(sample.fixed == witness["fixed_count"], "seven-test fixed count differs")
    return {38: [sample]}
