"""Instruments requiring two bits of clarification for the same reported counts."""

from __future__ import annotations

from .core import Panel, Table
from .implicit import _pack_columns
from .quartet import _grating
from .realize import circuit

SETTINGS = (0, 1, 4, 5)
COMPACT_SETTINGS = (0, 1, 2)


def _compact(h: int, group: int) -> tuple[Table, ...]:
    """Three settings, giving three distinct optimal counts with two spare tests."""
    half = 1 << (h-1)
    top = half*2
    split = h-group
    # Two common label groups use different subsets of the three seed bits.
    # Index names by label and primary pattern in increasing order.
    rows = []
    for tag, patterns in enumerate(((0, 1, 2), (1, 2, 3, 4, 7))):
        for x in range(top):
            u = x & 1
            v = ((x % (1 << split)) >> 1).bit_count() % 2
            q = (x >> split).bit_count() % 2
            if u + 2*v + 4*q in patterns:
                rows.append(x + tag*top)
    # Two more labels each fill one parity half. Moving from d to d+1
    # reverses the last primary bit by name on exactly one such group.
    start = len(rows)
    rows.extend(tag*top + x + half*(1 - x.bit_count() % 2)
                for tag in (2, 3) for x in range(half))
    columns = _pack_columns(rows, h+2)
    e = h-1
    return tuple(Table(len(rows), columns[:e] +
                       (columns[e] ^ (((1 << (d*half))-1) << start),)
                       + columns[e+1:]) for d in COMPACT_SETTINGS)


def clarification_tables(budget=3, *, group=None, limit=4096, compact=False) -> tuple[Table, ...]:
    """Return tables at d=0,1,4,5, or d=0,1,2 for the minimum-width example.

    The first h tests are the primary coordinates. Test h-1 alone changes
    by name. These are examples for winner-count reports. They need not
    preserve all the fixed profiles or the identities of the winners.
    """
    if type(budget) is not int or budget < 3:
        raise ValueError("use a budget of at least three")
    if group is None:
        group = budget//2
    if type(group) is not int or not 1 <= group <= budget//2:
        raise ValueError("the shorter group must have size 1 through half the budget")
    if type(compact) is not bool:
        raise ValueError("compact must be boolean")
    size = 2 if compact else 3
    if type(limit) is not int or limit < 1 or budget > limit.bit_length() or size << budget > limit:
        raise ValueError("too many names to expand at this limit")
    if compact:
        return _compact(budget, group)
    half = 1 << (budget-1)
    top = half*2
    # In setting 0 the five original labels occur on odd primary words.
    rows = [tag*top + v + half*(1 - v.bit_count() % 2)
            for tag in (5, 7, 4, 2, 6) for v in range(half)]
    split = budget-group
    for x in range(top):
        a = x & ((1 << split) - 1)
        if a.bit_count() % 2:
            parity = (x >> split).bit_count() % 2
            tag = 1 if parity else (3 if x & 1 else 0)
            rows.append(x + top*tag)
    columns = _pack_columns(rows, budget+3)
    e = budget-1
    return tuple(Table(len(rows), columns[:e] + (columns[e] ^ ((1 << (d*half))-1),)
                       + columns[e+1:]) for d in SETTINGS)


def clarification_panels(budget=3, *, group=None, device="grating", limit=512,
                         compact=False) -> tuple[Panel, ...]:
    """Change one input vector or one equal-power reference on a common device."""
    if device not in ("grating", "circuit"):
        raise ValueError("choose grating or circuit")
    tables = clarification_tables(budget, group=group, limit=limit, compact=compact)
    e, first = budget-1, tables[0]
    primary = first.columns[:e]
    extras = first.columns[e+1:]
    # The grating realizes four quarter turns together. In compact mode
    # repeat the final column on the fourth phase and omit it from use.
    phases = [t.columns[e] for t in tables]
    if compact:
        phases.append(phases[-1])
    union = Table(first.n, (*primary, *extras, *phases, 0))
    spec, probes = (_grating if device == "grating" else circuit)(union)
    common = probes[:-5]
    panels = tuple(Panel.from_dict(dict(**spec, probes=common[:e]+[p]+common[e:],
                                        invert=[0]*first.m)) for p in probes[-5:][:len(tables)])
    if tuple(p.compile() for p in panels) != tables:
        raise RuntimeError("physical realization disagrees with the count tables")
    return panels
