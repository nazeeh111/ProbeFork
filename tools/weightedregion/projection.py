"""Exact per-batch named differences in the guarded example."""

from math import comb

from .frontier import modes, word


def verify(t, a, b, w):
    layout = modes(t, a, b)
    rows = tuple(word(layout, w, True))
    X = 2 * sum(comb(t, h) for h, c in enumerate(layout) if c == "X")
    Y = 2 * sum(comb(t, h) for h, c in enumerate(layout) if c in "AB")
    all_c = ((2 << t) - 1) << 3
    report = {}
    for mask in range(1 << (t + 4)):
        parts = [{} for _ in range(2)]
        for row in rows:
            for arm in range(2):
                key = row[arm] & mask
                parts[arm][key] = parts[arm].get(key, 0) + 1
        bad = sum(n for x, y, n in rows if (parts[0][x & mask] == 1) != (parts[1][y & mask] == 1))
        if bad:
            assert mask & all_c == all_c
            report[mask & 7] = bad
    assert report == {
        1: w * Y + X + 2,
        2: w * Y + X + 2,
        3: 2,
        5: (w + 1) * Y + X,
        6: (w + 1) * Y + X,
    }
    return {
        "t": t,
        "layout": layout,
        "W": w,
        "X": X,
        "Y": Y,
        "full_context_plus_payload_mask": report,
    }


def main():
    return [verify(5, 1, 2, w) for w in (2, 3, 5, 11)]
