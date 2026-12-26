"""Compute all three-decision tie sets, including early stops, as bit sets."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .tables import require

# Primary maximization followed by minimum purchases.
Value = tuple[int, int]
Tree = tuple


@dataclass(frozen=True)
class Optimum:
    best: Value
    forced: tuple[Value, ...]
    trees: int


def choose(values):
    best = max(values)
    return best, [key for key, value in enumerate(values) if value == best]


def counts(words, f):
    return sum(1 << i for i, w in enumerate(words) if (w >> f) & 1)


def restrict(mask, reading):
    return mask & ~reading, mask & reading


def add(size, a, b):
    return a[0] + b[0], a[1] + b[1] - size


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def combine(offset, size, a, b):
    """Append two independent child policy sets in mixed radix."""
    out = 0
    for i in positions(b):
        out |= a << (offset + size * i)
    return out


def suffix(live, tests, menu):
    scores = [int(live.bit_count() == 1)]
    for j in menu:
        scores.append(sum(child.bit_count() == 1 for child in restrict(live, tests[j])))
    score, options = choose(scores)
    if 0 in options:
        return (score, 0), 1
    return (score, -live.bit_count()), sum(1 << i for i in options)


def branch(live, tests, menu):
    # Option zero means stop. Empty cells canonically stop too.
    n = live.bit_count()
    values, languages = [(int(n == 1), 0)], [1]
    b = len(menu)
    for slot, j in enumerate(menu):
        later = tuple(t for t in menu if t != j)
        (v0, s0), (v1, s1) = (suffix(part, tests, later) for part in restrict(live, tests[j]))
        values.append(add(n, v0, v1))
        languages.append(combine(1 + slot * b * b, b, s0, s1))
    best, options = choose(values)
    return best, sum(languages[i] for i in options)


@lru_cache(maxsize=512)
def optimum(m, words):
    n = len(words)
    tests = [counts(words, j) for j in range(m)]
    options, languages = [(int(n == 1), 0)], [1]
    d = 1 + (m - 1) ** 3
    for f in range(m):
        menu = tuple(i for i in range(m) if i != f)
        parts = restrict((1 << n) - 1, tests[f])
        (v0, s0), (v1, s1) = (branch(part, tests, menu) for part in parts)
        options.append(add(n, v0, v1))
        languages.append(combine(1 + f * d * d, d, s0, s1))
    best, indices = choose(options)
    return Optimum(best, tuple(options[1:]), sum(languages[i] for i in indices))


def unrank(m, code):
    if code == 0:
        return ()
    b = m - 1
    d = 1 + b**3
    f, children = divmod(code - 1, d * d)
    remaining = tuple(i for i in range(m) if i != f)

    def pair(slot):
        if slot == 0:
            return ()
        j, last = divmod(slot - 1, b * b)
        second = remaining[j]
        final = [()] + [(k, (), ()) for k in remaining if k != second]
        return second, final[last % b], final[last // b]

    return f, pair(children % d), pair(children // d)


def replay(m, words, tree):
    """Simulate a policy by individual word, checking its compatible set."""
    successes, spent = 0, 0
    for word in words:
        asked, answer, node = 0, 0, tree
        while node:
            test = node[0]
            require(0 <= test < m and not asked >> test & 1, "illegal test")
            asked |= 1 << test
            require(asked.bit_count() <= 3, "over budget")
            bit = (word >> test) & 1
            answer |= bit << test
            spent += 1
            node = node[1 + bit]
        survivors = [x for x in words if x & asked == answer]
        require(word in survivors, "lost target")
        successes += len(survivors) == 1
    return successes, -spent
