"""Finite controls for neutral sites and adjustments to a prescribed population size."""

from itertools import product
from collections import Counter
from random import Random

d, q, t = 3, 4, 1
K = 1 << (d + q + t)
L = {0, 1}
G = {2, 3}
H = set(range(8)) - L
assert len(G) == len(L) and H - G


def group(x):
    return 0 if x in L else 1 if x in G else 2


# The other two groups are identically zero, so omit them. In the reduced packing
# a,b,p are followed by h, five markers/auxiliary, one parity share and e.
hbit = 1 << 10
mark = 1 << 11
lift = 1 << 16
ebit = 1 << 17


def site(a, b, p, h, m=0, y=0):
    return a + 8 * b + 64 * p + h * hbit + (m + 8 * y) * mark


def pair(w):
    return ((w, 0, 1), (w, 1, 1))


def pty(x):
    return x.bit_count() & 1


def score(base):
    ans = []
    for flip in (1, 0):  # A then B
        ends = Counter()
        for w, e, ch in base:
            i = e ^ (flip * ch)
            x = (w >> (d * i)) & 7
            p = (w >> 6) & 15
            m = w // mark if group(x) == 1 else 0
            if x in L:
                tail = p
            elif m & 1:
                tail = 1 + 2 * (m >> 3) + (p & 8)
            else:
                tail = 2 * (p & 7)
            ends[i, x, tail] += 1
        ans.append(sum(n == 1 for n in ends.values()))
    return ans


def verify(rows):
    names = Counter(w for w, e, c in rows)
    changed = {w: c for w, e, c in rows}
    assert all(changed[w] == c for w, e, c in rows)
    a = [w + ebit * (e ^ c) for w, e, c in rows]
    b = [w + ebit * e for w, e, c in rows]
    assert len(rows) == len(set(a)) == len(set(b))
    # Mixed-cell criterion via direct interval witnesses.
    twins = [[w for w, n in names.items() if n == 2 and changed[w] == c] for c in (0, 1)]
    tested = 0
    for x, y in product([w for w in names if changed[w]], [w for w in names if not changed[w]]):
        if names[x] == names[y] == 2:
            continue
        for c, z in ((0, y), (1, x)):
            if names[z] == 2:
                continue
            assert any(not ((x ^ w) & (y ^ w)) for w in twins[c])
        tested += 1
    # All moments through k: the only nonzero signed terms after cancellation
    # must be the parity difference on P.
    difference = Counter(a)
    difference.subtract(b)
    for x, p, z in product(range(8), range(16), range(2)):
        w = site(x, x, p, 0) + z * lift
        sign = 1 if pty(x) ^ pty(p) ^ z else -1
        assert difference.pop(w) == sign and difference.pop(w + ebit) == -sign
    assert not any(difference.values())
    # Outside these masks the signed difference cancels by an omitted parity bit.
    checked = failed = 0
    for a0, a1, a2 in product((1, 8, 9), (2, 16, 18), (4, 32, 36)):
        base = ebit + lift + 15 * 64 + a0 + a1 + a2
        for extra in range(64):
            mask = base + extra * hbit
            left = Counter(x & mask for x in a)
            right = Counter(x & mask for x in b)
            checked += 1
            failed += Counter(left.values()) != Counter(right.values())
    print(
        "N",
        len(rows),
        "nontrivial mixed intervals",
        tested,
        "profile checks",
        checked,
        "failures",
        failed,
    )
    assert checked == 1728 and failed == (144 if len(rows) % 2 else 0)


def run():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    rows = []
    doubles = []
    for x, p in product(range(8), range(16)):
        rows.append((site(x, x, p, 0), pty(x) ^ pty(p), 1))
        if x not in L:
            continue
        for b, h, f in ((x, 1, 0), (x ^ 1, 0, 0), (x ^ 1, 1, x)):
            if pty(p) == f:
                w = site(x, b, p, h)
                rows.extend(pair(w))
                doubles.append(w)
    markers = set()
    singles = set()
    prefixes = set()
    for x, y, v, i in product(sorted(G), range(4), range(2), range(2)):
        c = y & 1
        prefixes.add(c)
        z = 7 * c
        a, b = (z, x) if i else (x, z)
        p = c + 8 * v
        w = site(a, b, p, 0, 7, y)
        singles.add(w)
        rows.append((w, i, 0))
        markers.add(site(a, b, p, 0))

    assert len(rows) == 256 and score(rows) == [160, 128]
    print("base", len(rows), "prescribed scores", score(rows), flush=True)
    for w in doubles:
        if (w >> 6) & 7 in prefixes:
            rows.extend(pair(w ^ (8 << 6)))
    for w in sorted(markers):
        rows.extend(pair(w + mark))
        rows.extend(((w + 3 * mark, 0, 0), (w + 3 * mark, 1, 0)))
    assert len(rows) == 344
    expanded = [(w + z * lift, e ^ z, c) for w, e, c in rows for z in (0, 1)]
    slots = [
        site(x, x, p, 1) + z * lift
        for x, p, z in product(sorted(H), range(16), range(2))
        if p % 8 not in prefixes
    ]
    Random(531).shuffle(slots)
    for w in slots[: (3 * K - len(expanded)) // 2]:
        expanded.extend(pair(w))
    assert len(expanded) == 3 * K
    odd = expanded.copy()
    i = next(i for i, (w, e, c) in enumerate(odd) if w in singles and not c)
    odd.pop(i)

    verify(expanded)
    verify(odd)


if __name__ == "__main__":
    run()
