"""Two sign-correct controls that agree whenever the setting is fixed."""

from probefork import Table, Utility
from probefork.generate import Family
from probefork.realize import circuit, grating

HEADS = (Utility(3, 1, -2), Utility(3, 7/4, -11/4))


def library(h=4):
    """Complete ordinary cubes, with four extra names at marked suffixes."""
    if type(h) is not int or not 4 <= h <= 10:
        raise ValueError("use a budget from 4 to 10 for explicit tables")
    p = 1 << (h-1)
    codes = [(i, j) for i in range(p) for j in range(4)] + [(p-4+j, 3) for j in range(4)]
    ordinary = [i+(j << (h-1)) for i, j in codes]
    x = y = control = 0
    for k, (i, j) in enumerate(codes):
        if i < p-4 and j == 0:
            if i.bit_count() % 2:
                y |= 1 << k
            else:
                x |= 1 << k
        if i >= p-4 and j == 3:
            if k >= 4*p:
                y |= 1 << k
            else:
                x |= 1 << k
        if j == 1 and i < (p//2+2):
            control |= 1 << k
    columns = [sum(((word >> j) & 1) << k for k, word in enumerate(ordinary))
               for j in range(h+1)]
    return Table(len(codes), (*columns, x, y, control))


def tables(h=4):
    joint = library(h)
    return tuple(Table(joint.n, joint.columns[:-3]+(c,)) for c in joint.columns[-3:-1])


def instrument(h=4, device="grating"):
    """Compile both settings as one changed gate stimulus or grating reference."""
    if device not in ("grating", "circuit") or type(h) is not int or not 4 <= h <= 6:
        raise ValueError("physical exports support budgets 4 to 6 and circuit or grating")
    t = library(h)
    spec, probes = (circuit if device == "circuit" else grating)(t)
    raw = dict(base=dict(**spec, probes=probes[:-3], invert=[0]*(len(probes)-3)),
               slot=len(probes)-3, arms={k: [v, 0] for k, v in
                                       zip(("left", "right", "control"), probes[-3:], strict=True)})
    family = Family.from_dict(raw)
    family.check()
    expected = tables(h)
    if (family.left.compile(), family.right.compile()) != expected:
        raise ValueError("device did not reproduce the two calibrations")
    return family
