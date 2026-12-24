"""Mix two matched pairs by the weight of additional parity shares.

Each name in a finite seed is a triple (ordinary word, reading A, reading B).
The example uses the 30-row ratio witness and a smaller six-row seed.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from math import comb

from probefork import Table
from probefork.realize import seed


def require(test, reason):
    if not test:
        raise ValueError(reason)


def named(pair):
    left, right = pair
    require(left.n == right.n and left.columns[:-1] == right.columns[:-1], "old tests differ")
    return tuple(
        (sum(bit << j for j, bit in enumerate(row[:-1])), row[-1], right.read(r, right.m - 1))
        for r, row in enumerate(left.rows())
    )


def sites(rows, width):
    groups = defaultdict(list)
    for word, a, b in rows:
        require(type(word) is int and 0 <= word < 1 << width, "ordinary site")
        require(a in (0, 1) and b in (0, 1), "nonbinary readings")
        groups[word].append((a, b))
    changed, unchanged = [], []
    for word, readings in groups.items():
        require(
            all(len(set(x)) == len(readings) for x in zip(*readings)),
            "duplicate complete word",
        )
        if len(readings) == 1:
            a, b = readings[0]
            (changed if a != b else unchanged).append((word, a, b))
    return tuple(sorted(changed)), tuple(sorted(unchanged))


def boundary(left, right, width, *, compact=False):
    """Keep common changed singletons. Separate the two kinds of singletons."""
    p, a = sites(left, width)
    q, b = sites(right, width)
    require(p == q and p, "need identical changed singletons")
    changed = {w for w, _, _ in p}
    fixed = {w for w, _, _ in a + b}
    require(
        all((x ^ y).bit_count() >= 3 for x in changed for y in fixed),
        "opposite singletons too close",
    )
    if compact:
        guards = {
            word
            for rows in (left, right)
            for word, a, b in rows
            if word not in changed and word not in fixed and a != b
        }
    else:
        guards = {w ^ (1 << bit) for w in changed for bit in range(width)} - changed
    return (
        p
        + tuple((w, 1 - i, i) for w in sorted(guards) for i in (0, 1))
        + tuple((w, i, i) for w in sorted(fixed) for i in (0, 1))
    )


def example(*, compact=False):
    old = named(seed("ratio"))
    p, _ = sites(old, 5)
    small = (*p, (0, 1, 0), (0, 0, 1))
    return old, boundary(old, small, 5, compact=compact), small


def region(weight, threshold, guards=True):
    if weight < threshold:
        return 0
    return 1 if guards and weight == threshold else 2


def expanded(seeds, width, shares, threshold, *, guards=True):
    """Direct reference expansion for small examples, in aligned name order."""
    require(0 <= shares <= 10 and 0 <= threshold <= shares, "small expansion only")
    common = []
    a, b = 0, 0
    for z in range(1 << shares):
        key = z.bit_count()
        for w, x, y in seeds[region(key, threshold, guards)]:
            a |= (x ^ (key & 1)) << len(common)
            b |= (y ^ (key & 1)) << len(common)
            common.append(w | z << width)
    ordinary = tuple(
        sum(((word >> j) & 1) << i for i, word in enumerate(common))
        for j in range(width + shares)
    )
    return tuple(Table(len(common), (*ordinary, c)) for c in (a, b))


def optimize(seeds, width, shares, threshold, budget, arm):
    """Exact count by symmetry of the unmeasured share positions.

    The hidden names include the full ordered share word. The multiplicity
    for each unobserved Hamming weight is counted, never merged as a tie.
    """
    require(type(shares) is int and shares >= 0, "shares")
    require(type(threshold) is int and 0 <= threshold <= shares, "threshold")
    require(type(budget) is int and 0 <= budget <= width + shares + 1, "budget")
    require(arm in (0, 1) and len(seeds) == 3, "menu")
    support = []
    old = sorted({row[0] for zone in seeds for row in zone})
    indices = {word: i for i, word in enumerate(old)}
    all_words = (1 << len(old)) - 1
    for seed_rows in seeds:
        sites(seed_rows, width)
        bits = [0, 0]
        for row in seed_rows:
            bits[row[1 + arm]] |= 1 << indices[row[0]]
        support.append(bits)
    columns = [
        sum(1 << i for i, w in enumerate(old) if w >> j & 1)
        for j in range(width)
    ]

    @cache
    def masses(free, ones, e):
        mass = defaultdict(int)
        for ones_left in range(free + 1):
            weight = ones + ones_left
            a, b = support[region(weight, threshold)]
            n = comb(free, ones_left)
            if e == -1:
                mass[a] += n
                mass[b] += n
            else:
                mass[(a, b)[e ^ (weight & 1)]] += n
        return tuple(mass.items())

    def count(words, free, ones, e):
        return sum((words & mask).bit_count() * n for mask, n in masses(free, ones, e))

    @cache
    def search(words, free, ones, e, left):
        n = count(words, free, ones, e)
        if n < 2:
            return n
        if left == 0:
            return 0
        cap = min(n, (1 << left) - int(n > (1 << left)))
        best = 0
        pairs = []
        if free:
            pairs.append(((words, free - 1, ones, e), (words, free - 1, ones + 1, e)))
        if e < 0:
            pairs.append(((words, free, ones, 0), (words, free, ones, 1)))
        for col in columns:
            side = words & col
            if 0 < side < words:
                pairs.append(((side, free, ones, e), (words ^ side, free, ones, e)))
        for a, b in pairs:
            if count(*a) in (0, n):
                continue
            score = search(*a, left - 1) + search(*b, left - 1)
            if score > best:
                best = score
                if best == cap:
                    break
        return best

    n = count(all_words, shares, 0, -1)
    solved = search(all_words, shares, 0, -1, budget)
    return dict(rows=n, solved=solved, states=search.cache_info().currsize)
