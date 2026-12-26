"""Sharp transfer loss when an unknown instrument can change one measurement."""

from __future__ import annotations

from probefork import Table
from probefork.realize import realize


def rows(h=4, aligned=4):
    """Yield ordinary readings, two versions of e, then a control.

    Use h-1 bits of each of two codes, h-3 membership tests and two indicators.
    Each arm appends just one of the last three columns.
    """
    if type(h) is not int or h < 4:
        raise ValueError("use at least four measurements")
    n, half = 1 << h, 1 << (h-1)
    if type(aligned) is not int or not 4 <= aligned <= n-4 or aligned % 2:
        raise ValueError("aligned must be even, from four to N minus four")
    r = half-4
    special = n-aligned == 4
    pairs = 1 if special else (n-aligned-4)//2
    core = ((0, 0), (0, 0), (1, r), (half-2, 3), (2, 1), (r, 2),
            (2, 1 if special else 2), (r, 2 if special else 1))
    for j in range(n):
        if j < 8:
            a, b = core[j]
            e = int(j in (1, 3, 6, 7))
            reverse = j in (4, 6) if special else j >= 4
            marker = int(j in (5, 6)) if special else (pairs % 2)*int(j == 4)
        else:
            b = j//2
            a = 3 if b == r else b
            e = j % 2
            reverse = b < 4+pairs
            marker = (j ^ b ^ int(special)) & 1
        code = tuple((x >> i) & 1 for x in (a, b) for i in range(h-1))
        shell = tuple(int(j.bit_length() == i+1) for i in range(3, h))
        flag = int(j in (3, 5, 6, 7, 8))
        control = int(j > half or j == 5)
        yield (*code, *shell, flag, marker, e, e ^ int(reverse), control)


def masks(h=4, aligned=4):
    """Bit j of column t gives the reading of test t on specimen j."""
    if type(h) is not int or h > 14:
        raise ValueError("explicit tables support up to fourteen purchases")
    return tuple(sum(v << j for j, v in enumerate(col))
                 for col in zip(*rows(h, aligned), strict=True))


def family(h=4, aligned=4, device="circuit"):
    """Compile a matched instance and check all shared-apparatus requirements."""
    if type(h) is not int or h > 7 or device not in ("circuit", "grating"):
        raise ValueError("use a circuit or grating at a budget of four through seven")
    return realize(Table(1 << h, masks(h, aligned)), device)
