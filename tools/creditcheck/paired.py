"""A stress test for the meaning of the evidence-priority guarantee.

Two arms have equal labeled response laws through b-1 and agree on the
optimal ideal, signed and fixed objectives. Their critical weights for
giving evidence priority to an adaptive policy differ by 2**b.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json

from .common import require
from .population import partition
from .utility import checkpoint_101, columns, lexicographic


def pair(b, standard=False):
    """Return the two menus as packed rows and a resolution-preserving control."""
    if b < 3 or (standard and b != 3):
        raise ValueError("use b>=3, or b=3 for the standard seven-test case")
    r = b - 2
    m = 1 << b
    width = 2 * b + int(standard)
    e = width - 1
    left = []
    right = []
    control = 0
    for i in range(2 * m):
        tied = i < m
        if tied:
            z = i // 2
            t = z % (1 << r)
            y = 0
            first = second = z >> r
        else:
            y = i - m
            # x_i = y_i xor y_last for i=1,...,b-2
            t = ((y >> 1) % (1 << r)) ^ ((1 << r) - 1 if y >> (b - 1) else 0)
            second = (y & 1) ^ (t.bit_count() % 2)
            first = second ^ (y >> (b - 1))
        word = t | (int(tied) << r) | (y << (r + 1))
        if standard:
            word |= ((t & 1) ^ tied) << (e - 1)
        left.append(word | first << e)
        right.append(word | second << e)
        control |= ((t if tied else y) & 1) << i
    return left, right, width, control


def profile(rows, mask):
    sizes = Counter(row & mask for row in rows)
    available = sum(q for q in sizes.values() if q == 1)
    if len(set(rows)) != len(rows):
        total = Counter(rows)
        available = sum(sizes[x & mask] == total[x] for x in rows)
    singleton = sum(q == 1 for q in sizes.values())
    return available, 2 * singleton - available, tuple(sorted(sizes.values()))


def check_family(a, b, width, control, h):
    n = len(a)
    full = (1 << n) - 1
    left, right = columns(a, width), columns(b, width)
    require(
        left[:-1] == right[:-1] and left[-1] not in (right[-1], full ^ right[-1]), "one detector"
    )
    require(left[-1].bit_count() == right[-1].bit_count() == control.bit_count(), "equal marginals")
    old = [x & ((1 << (width - 1)) - 1) for x in a]
    fixed = [x | ((control >> i & 1) << (width - 1)) for i, x in enumerate(old)]
    require(
        partition(a) == partition(b)
        and partition(old) == partition(fixed)
        and len(partition(a)) > len(partition(old)),
        "upgrade and control resolutions",
    )
    for extra in (left[-1], right[-1], control):
        cuts = (*left[:-1], extra)
        require(
            len({min(c, c ^ full) for c in cuts}) == width and 0 not in cuts and full not in cuts,
            "redundant tests",
        )
    mass = Counter(a)
    size = [mass[x] for x in a]
    # It suffices to check subsets of maximum matched size containing the
    # detector, since lower orders follow by marginalization.
    for js in combinations(range(width - 1), h - 2):
        mask = (1 << (width - 1)) + sum(1 << j for j in js)
        require(
            Counter(zip(size, (x & mask for x in a))) == Counter(zip(size, (x & mask for x in b))),
            "different low-order labeled counts",
        )


def measure(b, standard=False):
    m = 1 << b
    a, z, width, c = pair(b, standard)
    check_family(a, z, width, c, b)
    detector = width - 1
    x = [*range(b - 2), detector]
    ys = list(range(b - 1, 2 * b - 1))
    all_x = sum(1 << j for j in x)
    all_y = sum(1 << j for j in ys)
    sides = []
    for j, rows in enumerate((a, z)):
        forced = lexicographic(rows, width, b)
        target = (m, 0 if j else -m)
        require(max(forced) == target, "adaptive optimum")
        # Include every fixed schedule length through b.
        fixed = set()
        for h in range(b + 1):
            for tests in combinations(range(width), h):
                count, score, _ = profile(rows, sum(1 << i for i in tests))
                fixed.add((count, score))
        require(max(fixed) == (m, -m) and (m - 1, m - 1) in fixed, "fixed optimum")
        r, s, _ = profile(rows, all_y)
        require((r, s) == (m - 1, m - 1), "lower choice")
        contrast = profile(rows, all_x | (1 << ys[0]))
        require(contrast[:2] == (m // 2, -m // 2 if j else m // 2), "boundary batch")
        sides.append(
            dict(
                forced=forced,
                adaptive=target,
                fixed=max(fixed),
                lower=(r, s),
                critical=s - target[1],
                contrast=contrast,
            )
        )
    require(sides[0]["contrast"][-1] != sides[1]["contrast"][-1], "profiles must diverge")
    return dict(budget=b, rows=2 * m, width=width, arms=sides)


def report(rows, width, b, tests, params):
    """Use the actual signed reader on every row of an explicit policy."""
    a, c, d, e, f, g, t = params
    count = signed = positive = 0
    for w in rows:
        mask = sum(1 << test for test in tests(w))
        require(mask.bit_count() == b, "repeated test")
        selected = [x for x in rows if not ((x ^ w) & mask)]
        size = len(selected)
        logits = [a * size + c, d * size + e]
        for column in columns(selected, width):
            k = column.bit_count()
            logits.append(f * size + g + t * size * min(k, size - k))
        chosen = logits.index(max(logits))
        ready = min(selected) == max(selected)
        ok = (
            chosen == int(size > 1)
            if ready
            else chosen >= 2 and len({(x >> (chosen - 2)) & 1 for x in selected}) == 2
        )
        signed += int(ready) if ok else -1
        count += int(ready)
        positive += int(ready and ok)
    return dict(
        available=count,
        certified=positive,
        signed=signed,
        utility=signed + 2 * len(rows) * (count - len(rows)),
    )


def schedules(b, standard=False):
    from fractions import Fraction

    params = tuple(map(Fraction, checkpoint_101()["verdict"]))
    m = 1 << b
    a, z, width, _ = pair(b, standard)
    x = [*range(b - 2), width - 1]
    ys = list(range(b - 1, 2 * b - 1))
    outputs = []
    for j, rows in enumerate((a, z)):
        y = report(rows, width, b, lambda w: ys, params)
        tag = report(rows, width, b, lambda w: [*x, b - 2], params)
        adaptive = report(rows, width, b, lambda w: ys if w >> ys[0] & 1 else [ys[0], *x], params)
        require(y["signed"] == y["certified"] == m - 1, "positive schedule")
        require(tag["signed"] == -m and tag["certified"] == 0, "tie schedule")
        if j:
            require(
                adaptive["signed"] == 0
                and adaptive["certified"] == m // 2
                and adaptive["available"] == m,
                "adaptive schedule",
            )
        outputs.append(dict(y=y, tag=tag, adaptive=adaptive))
    return outputs


def run():
    examples = []
    for b, standard in ((3, False), (3, True), (4, False), (5, False), (6, False)):
        claims = measure(b, standard)
        if b <= 4:
            claims["reader_101"] = schedules(b, standard)
        examples.append(claims)
    return examples


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
