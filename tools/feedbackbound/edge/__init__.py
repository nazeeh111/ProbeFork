"""One changed binary test with a single purchase and complete-class credit."""

from __future__ import annotations

from probefork import Table


def bounds(m: int, w: int, *, both: bool = False) -> tuple[int, int] | None:
    """Inclusive population range for a count premium of w, or None if empty."""
    if type(m) is not int or type(w) is not int or min(m, w) < 1 or type(both) is not bool:
        raise ValueError("expected positive integer width and class cap, and a boolean flag")
    if m < 3 or (both and w == 1):
        return None
    if both:
        return 2 * w + 1, w * (2 + (1 << (m - 2)))
    return w + 3, w * (1 + (1 << (m - 1)))


def _labels(amount, w, start):
    """Yield a label and the two class sizes under the changed test."""
    label = start
    while amount:
        size = min(2 * w, amount)
        zero = min(w, max(size - 1, 1))
        yield label, zero, size - zero
        label += 1
        amount -= size


def _one(w, n):
    # Bits from least to most significant are e, x and the label.
    if n <= 3 * w + 1:
        u = min(w, n - w - 2)
        v = n - w - u - 1
        return [3] * w + [2] * u + [0] * v + [4], [3] * (w + u) + [1] * v + [4]
    a = [3] * w + [0, 1] * w
    b = [2] * w + [1, 1] * w
    for z, low, high in _labels(n - 3 * w, w, 1):
        a.extend([z << 2] * low + [(z << 2) | 1] * high)
        b.extend([z << 2] * (low + high))
    return a, b


def _both(w, n):
    # Bits from least to most significant are e, x, y and the label.
    a = [2] * w + [5] + [4] * (w - 1)
    b = [2] + [3] * (w - 1) + [5] * w
    for z, low, high in _labels(n - 2 * w, w, 0):
        fixed = [z << 3] * low + [(z << 3) | 1] * high
        a.extend(fixed)
        b.extend(fixed)
    return a, b


def _table(m, words):
    if max(words) >= 1 << m:
        raise ValueError("payload exceeds the width")
    cols = tuple(sum(((x >> j) & 1) << i for i, x in enumerate(words)) for j in range(m))
    return Table(len(words), cols)


def _size(m, n, limit):
    if (
        type(limit) is not int
        or type(m) is not int
        or type(n) is not int
        or not 1 <= n <= limit
        or not 1 <= m <= limit
    ):
        raise ValueError("expected positive integers with population and width within limit")


def pair(m: int, w: int, n: int, *, both: bool = False, limit: int = 4096) -> tuple[Table, Table]:
    """Make a sharp pair. Only test 0 differs. Cap A alone or both settings."""
    _size(m, n, limit)
    interval = bounds(m, w, both=both)
    if interval is None or not interval[0] <= n <= interval[1]:
        raise ValueError("no pair can achieve this premium with the specified caps")
    a, b = (_both if both else _one)(w, n)
    return _table(m, a), _table(m, b)


def _two(w, n, both):
    """Two tests. A positive premium requires a single pure branch on each test."""
    best = (0, 0, 0, 0, 0)
    cap = w if both else n
    for a in range(1, min(w, n - 2) + 1):
        if n - a > 2 * w:
            continue
        lo, hi = max(1, n - a - w), min(w, n - a - 1)
        for b in (a, n - a):
            if b > cap or not 2 <= n - b <= 2 * cap:
                continue
            low, high = max(1, n - b - cap), min(cap, n - b - 1)
            for u, v in ((lo, high), (hi, low)):
                gain = max(a, u) + max(b, v) - max(a + b, u + v)
                if gain > best[0]:
                    best = gain, a, b, u, v
    return best


def maximum(m: int, w: int, n: int, *, both: bool = False) -> int:
    """Maximum pooled C minus M, including populations where saturation is impossible."""
    interval = bounds(m, w, both=both)
    if type(n) is not int or not 1 <= n <= (w << m):
        raise ValueError("population must fit within the capped table")
    if m == 2:
        if not both:
            return max(0, min(w - 2, n - 5, 3 * w - n))
        # The two pure branches of the ordinary test coincide or are opposite.
        same = min(n // 3 - 1, w - (n + 2) // 3)
        opposite = min(n - 5, 2 * w - n - 1)
        return max(0, same, opposite)
    if interval is None or n > interval[1]:
        return 0
    if n >= interval[0]:
        return w
    return max(0, min(w - 1, n - 3))


def best_pair(
    m: int, w: int, n: int, *, both: bool = False, limit: int = 4096
) -> tuple[Table, Table]:
    """A maximizing pair for any feasible size, including a zero maximum."""
    _size(m, n, limit)
    g = maximum(m, w, n, both=both)
    if g == w:
        return pair(m, w, n, both=both, limit=limit)
    if g == 0:
        a = [i // w for i in range(n)]
        b = [word ^ 1 for word in a]
    elif m == 2:
        found, x, y, u, v = _two(w, n, both)
        if found != g:
            raise ValueError("two-test optimizers disagree")
        a = [0] * x + [3] * u + [2] * (n - x - u)
        if x == y:
            b = [0] * y + [3] * v + [2] * (n - y - v)
        else:
            b = [1] * v + [0] * (x - v) + [2] * y
    else:
        # The lower one-cap construction at the smaller target g, with u=1.
        other = n - g - 2
        a = [3] * g + [2] + [0] * other + [4]
        b = [3] * (g + 1) + [1] * other + [4]
    return _table(m, a), _table(m, b)
