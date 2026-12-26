"""Binary support indexing and independent report generation from released inputs."""

from __future__ import annotations

import gzip
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "probefork" / "data"


def require(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def seed(compact, d):
    if compact:
        require(d in (0, 1, 2), "compact index")
        # Word order is u, v, q, s, t, from the low bit upwards.
        mask = (0x96969E07, 0x96699E07, 0x69699E07)[d]
        return tuple(i for i in range(32) if (mask >> i) & 1)
    require(d in (0, 1, 4, 5), "six-test index")
    # Reconstruct by deciding which labels occur at each primary word.
    labels = (5, 7, 4, 2, 6)
    words = []
    for x in range(8):
        a = (x & 3) in (1, 2)
        b = bool(x & 4)
        for j in labels[:d] if a == b else labels[d:]:
            words.append(x + 8 * j)
        if a:
            words.append(x + 8 * (1 if b else 3 if x == 1 else 0))
    require(len(words) == len(set(words)) == 24, "six-test seed")
    return tuple(sorted(words))


def support(n, cols):
    words = tuple(sorted(sum(((v >> i) & 1) << b for b, v in enumerate(cols)) for i in range(n)))
    require(n == len(set(words)), "duplicate word")
    return words


def records(m):
    name = {5: "strict", 6: "named", 7: "seven"}[m]
    path = DATA / (name + ".tsv.gz")
    with gzip.open(path, "rt", encoding="ascii") as f:
        for index, line in enumerate(f):
            nums = list(map(int, line.split()))
            if m == 5:
                n, w, a, b = nums
                arms = tuple(tuple(i for i in range(32) if mask >> i & 1) for mask in (a, b))
            else:
                if m == 6:
                    n, w, *cols = nums
                else:
                    n, w, cols = 34, 1, nums[5:]
                require(len(cols) == m + 2, "columns")
                arms = tuple(support(n, cols[: m - 1] + [x]) for x in cols[m - 1 : m + 1])
            require(all(len(arm) == n for arm in arms), "source size")
            yield index, w, arms


def axes(m, k):
    return tuple(sorted(combinations(range(m), k), key=lambda v: v[::-1]))


def grid(words, js):
    cells = [0] * (1 << len(js))
    for x in words:
        cells[sum(((x >> j) & 1) << b for b, j in enumerate(js))] += 1
    return tuple(cells)


def summarize(m, r, words):
    entries = [m, len(words), r]
    for pair in axes(m, 2):
        entries.extend(grid(words, pair))
    for triple in axes(m, 3):
        winners = tuple(x for x, n in enumerate(grid(words, triple)) if n == 1)
        for subset in axes(3, r):
            entries.extend(grid(winners, subset))
    return tuple(entries)


def decode(row, report):
    count, *data = map(int, row.split())
    n = report[1]
    require(len(data) == n * count, "truncated solver response")
    supports = tuple(tuple(data[i : i + n]) for i in range(0, len(data), n))
    require(len(set(supports)) == len(supports), "support repeated")
    require(all(tuple(sorted(set(s))) == s for s in supports), "invalid support order")
    return supports
