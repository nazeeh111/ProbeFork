"""Variant with exactly four fixed batches changing any named certifications."""

from math import comb

from .frontier import guard, word


def layout(t, b, d):
    assert t % 2 == 1 and 3 <= b < d <= (t - 1) // 2
    s = "A" * b + "X" * (d - b) + "Z" * ((t + 1) // 2 - d)
    return s + s[::-1].replace("A", "B")


def construct(t, b, d, w):
    yield from word(layout(t, b, d), w, False)
    e = 1 << (t + 3)
    for a in (0, (1 << t) - 2):
        for x in (0, e):
            q = guard | (a << 3) | x
            yield q, q ^ e, 1


def check(t, b, d, w):
    data = tuple(construct(t, b, d, w))
    n = sum(v for _, _, v in data)
    X = 2 * sum(comb(t, i) for i, z in enumerate(layout(t, b, d)) if z == "X")
    Y = 2 * sum(comb(t, i) for i, z in enumerate(layout(t, b, d)) if z in "AB")
    j = (n - 4 - X) // 2
    assert Y + 4 < j < j + 4 < n // 2 - 2
    for arm in (0, 1):
        table = {row[arm]: row[2] for row in data}
        assert len(table) == len(data)
        counts = [sum(v for x, v in table.items() if x >> i & 1) for i in range(t + 4)]
        assert counts == [j + 4, j, Y + 4, n // 2 - 2] + [n // 2] * t
    rows = set(data)
    for i in range(4, t + 2):

        def swap(v, i=i):
            return v ^ (3 << i) if (v >> i) & 3 in (1, 2) else v

        assert {(swap(x), swap(y), v) for x, y, v in rows} == rows
    report = {}
    checked = 0
    for u in range(t):
        for k in range(32):
            mask = (((1 << u) - 1) << 4) | (k & 15) | ((k >> 4) << (t + 3))
            parts = [{}, {}]
            for x, y, v in data:
                for arm, q in ((0, x), (1, y)):
                    key = q & mask
                    entry = parts[arm].setdefault(key, [0, 0])
                    entry[int(v > 1)] += 1
            checked += comb(t - 1, u)
            if mask.bit_count() <= t + 1:
                assert parts[0] == parts[1]
            assert sorted(parts[0].values()) == sorted(parts[1].values())
            bad = sum(
                v
                for x, y, v in data
                if (sum(parts[0][x & mask]) == 1) != (sum(parts[1][y & mask]) == 1)
            )
            if bad:
                assert (mask >> 3) == (1 << (t + 1)) - 1
                report[mask & 7] = bad
    assert checked == 1 << (t + 4)
    first = (Y - 2) * w + X
    second = (w + 1) * Y + X + 4
    assert report == {1: first, 2: first, 5: second, 6: second}
    return {
        "t": t,
        "layout": layout(t, b, d),
        "W": w,
        "N": n,
        "X": X,
        "Y": Y,
        "batches_by_symmetry": checked,
        "full_context_plus_payload_mask": report,
    }


def main():
    return check(9, 3, 4, 3)
