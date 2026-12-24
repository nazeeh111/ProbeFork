"""Independent test of the sparse one-exchange example and stronger inclusion result.

Use Python 3.11+ with no third-party packages. Rows are tuples of ordinary
readings followed by the marker p and the bank reading e. Input dimensions
6 and 7 get a complete decision program. Larger dimensions check explicit
trees and the exceptional balanced-split obstruction only.
"""

import json
from functools import cache
from itertools import combinations


def menus(b):
    n = 1 << b

    def cube(x):
        coords = []
        for j in range(b):
            for center in (0, 15):
                target = center if center ^ x == 1 << j else x
                coords.append((target >> j) & 1)
        if x.bit_count() <= 1 or (x ^ 15).bit_count() <= 1:
            marker = x & 1
        else:
            marker = int((x ^ 14).bit_count() == 1)
        return (*coords, marker)

    # Compile both banks independently of the released generator.
    z = tuple([0, 1] + [(48 >> j) & 1 for j in range(1, b) for _ in range(2)] + [0])
    large = list(map(cube, range(n))) + [z]
    star = [0, 15] + [15 ^ (1 << j) for j in range(b)] + [14 ^ (1 << j) for j in range(1, b)]
    small = list(map(cube, star)) + [z]
    obligations = (0, 15, len(large) + len(small) - 1)
    for j in range(1, b):
        for second in (False, True):
            v = list(z)
            v[2 * j] ^= 1
            if second:
                v[2 * j + 1] ^= 1
            small.append(tuple(v))
    assert len(small) == 4 * b
    changed = (15, n + 2)
    a = [(*w, 0) for w in large] + [(*w, 1) for w in small]
    c = [(*w[:-1], w[-1] ^ (i in changed)) for i, w in enumerate(a)]
    assert len(set(a)) == len(a)
    assert sorted(a) == sorted(c)

    # A set of tests isolates a word iff it hits each minimal disagreement.
    # The full word counts agree, so only the changed names need testing.
    def minimal_differences(t, i):
        words = [sum(v << j for j, v in enumerate(w)) for w in t]
        d = sorted({w ^ words[i] for w in words if w != words[i]}, key=int.bit_count)
        out = set()
        for x in d:
            if all(y & x != y for y in out):
                out.add(x)
        return out

    assert all(minimal_differences(a, i) == minimal_differences(c, i) for i in changed)
    return a, c, obligations, changed


def explicit(rows, b, preserve):
    cells = {}
    for i, w in enumerate(rows):

        def low(j):
            return w[2 * j]

        def high(j):
            return w[2 * j + 1]

        if w[-1]:
            z = sum(low(j) << j for j in range(1, b))
            if (z ^ 14).bit_count() <= 1:
                final = low(0)
            elif (z ^ 48).bit_count() == 1:
                final = high((z ^ 48).bit_length() - 1)
            else:
                final = low(0)
            key = (1, z, final)
        elif preserve:
            r = high(0)
            suffix = low if r else high
            key = (0, r, *(suffix(j) for j in range(1, b)))
        elif low(5):
            ordinary = tuple(low(j) for j in range(b) if j not in (4, 5))
            final = high(0) if not any(ordinary) else low(4)
            key = (0, 1, ordinary, final)
        else:
            suffix = low if low(3) else high
            key = (0, 0, low(3), *(suffix(j) for j in range(b) if j not in (3, 5)))
        cells.setdefault(key, []).append(i)
    return sorted(i for group in cells.values() if len(group) > 1 for i in group)


def obstruction(a, b):
    """At each partial fixing of extra ordinary coordinates, check possible halves."""

    def balanced(group):
        return {i for i, c in enumerate(zip(*group, strict=True)) if 2 * sum(c) == len(group)}

    for j in range(1, 4):
        zero = [w for w in a if not w[-1] and w[2 * j + 1] == 0]
        assert len(zero) == 2 ** (b - 1)
        extra = tuple(range(6, b))
        for k in range(len(extra) + 1):
            for fixed in combinations(extra, k):
                current = [r for r in zero if not any(r[2 * i + 1] for i in fixed)]
                assert len(current) == 2 ** (b - k - 1)
                available = set(extra) - set(fixed)
                # Every test must eliminate a remaining neighbor of L.
                necessary = {2 * i + 1 for i in range(b)} | {2 * b}
                assert balanced(current) & necessary == {1} | {2 * i + 1 for i in available}
                # After q0^H=1 the only balanced tests are the fresh extra coordinates.
                right = [v for v in current if v[1]]
                assert len(right) == len(current) // 2
                assert balanced(right) == {2 * i + d for i in available for d in (0, 1)}


def exact(rows, b, keep, changed):
    size = len(rows)
    base = size + 1
    goals = sum(1 << r for r in keep)
    first, second = (1 << r for r in changed)
    cuts = [sum(v << i for i, v in enumerate(col)) for col in zip(*rows, strict=True)]

    @cache
    def value(s, h):
        if s.bit_count() == 1:
            p = bool(s & goals)
            # A mandatory success on a word required to be missed makes
            # the total negative. A valid stop in an impure cell scores zero.
            return (
                base + p,
                base * p + 1,
                base + bool(s & (first | second)),
                1 - base * bool(s & first),
                1 - base * bool(s & second),
            )
        if not h:
            return (0, 0, 0, 0, 0)
        u = v = w = x = y = 0
        seen = set()
        for c in cuts:
            a = s & c
            if not a or a == s or a in seen:
                continue
            d = s ^ a
            seen.update([a, d])
            uu, vv, ww, xx, yy = value(a, h - 1)
            pu, pv, pw, px, py = value(d, h - 1)
            u = max(u, uu + pu)
            v = max(v, vv + pv)
            w = max(w, ww + pw)
            x = max(x, xx + px)
            y = max(y, yy + py)
        return u, v, w, x, y

    u, v, w, x, y = value((1 << size) - 1, b + 1)
    states = value.cache_info().currsize
    value.cache_clear()
    assert divmod(u, base) == (size - 3, 2)
    assert divmod(w, base) == (size - 3, 2)
    target = 49 if b == 6 else 58
    assert divmod(v, base) == (3, target if rows[15][-1] == 0 else size - 4)
    assert (x, y) == ((size - 4, size - 5) if rows[15][-1] == 0 else (size - 5, size - 4))
    return {
        "states": states,
        "best_total_then_kept": divmod(u, base),
        "best_kept_then_total": divmod(v, base),
        "best_total_then_exchanged": divmod(w, base),
        "total_if_forced_miss": [x, y],
    }


def audit(b):
    a, c, keep, flips = menus(b)
    n = len(a)
    assert sum(r[-2] for r in a) == 4 * b - 1
    for rows in (a, c):
        assert explicit(rows, b, False) == [0, 8, 32]
    lost = explicit(c, b, True)
    assert len(lost) == 4 and set(lost).isdisjoint(keep)
    obstruction(a, b)
    out = {
        "b": b,
        "N": n,
        "protected": keep,
        "exchanged": flips,
        "B_protected_tree": n - len(lost),
        "both_exchanged_tree": n - 3,
    }
    if b <= 7:
        out["A"] = exact(a, b, keep, flips)
        out["B"] = exact(c, b, keep, flips)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled.")
    print(json.dumps([audit(b) for b in range(6, 12)], indent=2))
