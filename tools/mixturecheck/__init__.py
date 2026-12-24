"""Independent checks of the implicit threshold instrument.

Only the five ordinary masks and two distinguished masks in the paper
supply the 30-row input. The three-slice construction is rebuilt here.
"""

from __future__ import annotations

from functools import cache
from math import comb

ARMS = ("left", "right", "base")
RULES = ("distance", "union")


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def rejects(call, *args, error=ValueError, **kwargs):
    try:
        call(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"expected {error.__name__} from {call!r}")


@cache
def slices(rule):
    """Rows are (site, raw left bit, raw right bit). No parity mask yet."""
    check(rule in RULES, "boundary rule")
    columns = (638186392, 946740766, 1066377184, 1072700416, 1073733632)
    left, right = 357390677, 725796557
    low = []
    for i in range(30):
        w = sum(((mask >> i) & 1) << j for j, mask in enumerate(columns))
        low.append((w, left >> i & 1, right >> i & 1))
    changed = {w for w, a, b in low if a != b}
    fixed = {w for w, a, b in low if a == b}
    singles = {w for w in range(32) if sum(x == w for x, _, _ in low) == 1}
    common = [row for row in low if row[0] in singles & changed]
    high = common + [(0, 0, 1), (0, 1, 0)]
    protected = fixed & singles
    check(len(common) == 4 and protected == {0, 24}, "seed")
    if rule == "union":
        guards = changed - singles
    else:
        guards = {
            site for site in range(32) if min((site ^ w).bit_count() for w, _, _ in common) == 1
        }
    middle = common + [
        (w, x, x ^ int(w in guards)) for w in sorted(protected | guards) for x in range(2)
    ]
    check(len(middle) == (22 if rule == "union" else 32), "boundary size")
    return tuple(tuple(sorted(s)) for s in (low, middle, high))


def zone(weight, threshold):
    return 0 if weight < threshold else (1 if weight == threshold else 2)


def total(t, b, rule):
    return sum(comb(t, i) * len(slices(rule)[zone(i, b)]) for i in range(t + 1))


def table(t, b, rule):
    """Expand small tagged tables in increasing ordinary-site then left-bit order."""
    check(0 <= t <= 8, "expansion too large")
    data = []
    for z in range(1 << t):
        w = z.bit_count()
        rows = slices(rule)[zone(w, b)]
        for site, a, c in sorted(rows, key=lambda row: (row[0], row[1] ^ (w & 1))):
            base = (z << 5) + site
            data.append(
                (base + ((a ^ (w & 1)) << (t + 5)), base + ((c ^ (w & 1)) << (t + 5)), base)
            )
    result = dict(zip(ARMS, zip(*data, strict=True), strict=True))
    check(len(data) == total(t, b, rule), "expanded population")
    for arm in ARMS[:2]:
        check(len(set(result[arm])) == len(data), "complete words collide", arm)
    return result


def bits(words, width):
    return tuple(sum(1 << i for i, w in enumerate(words) if w & (1 << j)) for j in range(width))


def survivor(columns, n, history):
    current = (1 << n) - 1
    for j, x in history:
        current &= columns[j] if x else ~columns[j]
    return current


def indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low
