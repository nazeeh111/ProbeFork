"""Binary fixtures. Bit j of a mask is specimen j's reading."""

import json
from pathlib import Path

# Six shared tests, two versions and a control.
SEED = (51, 197, 42769, 55015, 31677, 18233, 15, 240, 27)
TIE = (170, 204, 43520, 52224, 61440, 322, 15, 240, 26112)
PUBLIC = (2, 0, 4, 4, 4, 5, 1)
ASSISTED = (6, 0, 5, 1, 2, 4, 2)

# The two feasibility checks from the pilot streams. Changed test moved from index 3 to 6.
PILOTS = {
    "output": (30275, 11428, 36783, 34185, 25090, 9684, 10434, 9266, 11792, 37256),
    "aperture": (63535, 65375, 16396, 16548, 17031, 32463, 561, 33153, 32914, 16428),
}

PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text())


def bits(x, width):
    return tuple(x >> j & 1 for j in range(width))


def packed(rows):
    return tuple(sum(v << i for i, v in enumerate(col)) for col in zip(*rows, strict=True))


def markers(r, p):
    """Within each group give distinct words. Every column has non-power-of-two mass."""
    width = (max(p, r-p)-1).bit_length()
    complement = (1 << width)-1
    count = p//2 + (r-p)//2
    for i, size in enumerate((p, r-p)):
        for j in range(1, 1+size//2):
            yield bits(j, width)
            yield bits(j ^ complement, width)
        if size % 2:
            yield (int(i == 1 and count.bit_count() == 1),)*width


def capacity(h=3, r=8):
    """2^h+r names. Complete words distinct for h≥4, r≥8 and the original seed."""
    if h < 3 or r < 4:
        raise ValueError("h >= 3 and r >= 4 required")
    if h == 3:
        if r == 8:
            return SEED
        selected = (*range(8), 8, 10, 11, 15, *([8]*(r-4)))
        return tuple(sum((c >> i & 1) << j for j, i in enumerate(selected)) for c in SEED)

    q = 1 << (h-2)
    mask = 2*q-1

    def code(i):
        return i + q*((i ^ (i >> 1)) & 1) if i else mask

    def record(t, b, a, p, w, extra, x, y, control):
        return (t, *bits(b, h-2), *bits(a, h-1), *bits(p, h-1),
                *bits(w, h-1), *extra, x, y, control)

    pos = 5 + r % 2 if r >= 8 else 2
    tags = list(markers(r, pos)) if r >= 8 else [()] * r
    rows = []
    for t in (0, 1):
        for y in (0, 1):
            for i in range(q):
                a = code(i) ^ (t*mask)
                if not t:
                    b = q-1 if y and not i else i
                    p = code(i ^ 1) ^ (mask if y and i != 1 else 0)
                    w = 0
                else:
                    b = q-1 if not y and i == 1 else 0
                    p = mask if y and i == 1 else 0
                    w = i + q*(y ^ (i.bit_count() & 1))
                rows.append(record(t, b, a, p, w, (0,)*len(tags[0]), 1-y, y, 1-t))
    for i, tag in enumerate(tags):
        rows.append(record(0, 0, mask if i < pos else 0, 0, 0, tag, 0, 0, 0))
    return packed(rows)



def placement(h):
    """Two ordinary twin swaps attaining both losses at all budgets h >= 3."""
    if h < 3:
        raise ValueError("h >= 3 required")
    rows = []

    def row(u, v, w, j, x=0, y=0, z=0, control=0, count=2):
        rows.extend([(u, v, *bits(w, h-3), *bits(j, h-1), x, y, z, control)]*count)

    for d in (0, 1):
        row(1, 0, 0, 0, d, d, 1-d, count=1)
        row(0, 1, 0, 0, d, 1-d, d, count=1)
    for j in (1, 2):
        row(0, 0, 0, j, count=1)
    for j in range(4):
        d = j.bit_count() % 2
        row(1, 1, 0, j, d, 1-d, 1-d, 1)
    for d in (0, 1):
        row(0, 0, 0, 0, d, d, d)
    row(0, 0, 0, 3)
    for i in range(h-3):
        for d in (0, 1):
            row(1, 0, 1 << i, 0, d, d, d, 1)
            row(0, 1, 1 << i, 0, d, d, d)
        for j in (1, 2):
            row(0, 0, 0, j + (4 << i))
    return packed(rows)
