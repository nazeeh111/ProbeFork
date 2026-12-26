"""Actual binary instruments for the terminal-reward depth theorem.

Name blocks are supplied as pairs of an ordinary word and a mask of settings
on which the variable test is positive. Tag bits come first, then ordinary
block bits in increasing order of significance, then the variable test.
"""

from probefork import Table


def _tag(settings, length, bits, rows):
    if not rows or length < 0 or settings < 2:
        raise ValueError("empty block, negative tag length or too few settings")
    n = len(rows)*(1 << length)
    same = tuple(sum(((i//len(rows) >> b) & 1) << i for i in range(n))
                 for b in range(length))
    same += tuple(sum(((rows[i % len(rows)][0] >> b) & 1) << i for i in range(n))
                  for b in range(bits))
    return tuple(Table(n, (*same, sum(
        (((i//len(rows)).bit_count() ^ (rows[i % len(rows)][1] >> z)) & 1) << i
        for i in range(n)))) for z in range(settings))


def split(k, settings, copies, names=1):
    """Separate the first copies of every name after the tags."""
    if k < 1 or not 1 <= copies < settings:
        raise ValueError("invalid block")
    return _tag(settings, k, 0, [(0, (1 << copies)-1)]*names)


def symmetric(k, worlds, names):
    """Two equal unsuccessful cells, with one or two copies of each name."""
    if k < 1 or names < 2 or not names <= worlds <= 2*names:
        raise ValueError("infeasible cell")
    return _tag(2, k, 0, [(0, 0), (0, 3)]*(worlds-names)+[(0, 1)]*(2*names-worlds))


def missing(k, settings, deficit, names):
    """A nearly complete cell and its smaller companion for the induction."""
    if k < 1 or settings < 3 or not 0 < deficit < names:
        raise ValueError("infeasible deficit")
    all_settings = (1 << settings)-1
    rows = [(0, all_settings-1)]*deficit+[(0, all_settings)]*(names-deficit)
    if deficit == 1:
        rows.append((0, 0))
    return _tag(settings, k, 0, rows)


def add(k, settings, first, second):
    """Arbitrary two unsuccessful cell sizes below one parent."""
    if k < 1:
        raise ValueError("positive matching order required")
    rows = []
    for side, (worlds, names) in enumerate((first, second)):
        if names < 2 or not names <= worlds <= settings*names:
            raise ValueError("infeasible cell")
        q, r = divmod(worlds, names)
        rows.extend((side, (1 << (q+(i < r)))-1) for i in range(names))
        rows.extend([(side, 0)]*2)
    return _tag(settings, k, 1, rows)


def doubling(k, settings, copies):
    """Public optima exchanging two partial identifications for one."""
    if k < 1 or not 0 < 2*copies <= settings:
        raise ValueError("invalid doubling case")
    whole = (1 << settings)-1
    s, t = (1 << copies)-1, (1 << (2*copies))-1
    # Bits 0..3 are A,B,C,D respectively. The first and second four
    # rows each have a constant sum of ordinary words over active names.
    rows = [(1, s), (2, s), (0, whole ^ s), (3, whole ^ s),
            (12, t), (0, t), (4, whole ^ t), (8, whole ^ t)]
    for word in sorted({x for x, _ in rows}):
        rows.extend([(word, 0)]*2)
        if word not in (1, 2, 12):
            rows.extend([(word, whole)]*2)
    return _tag(settings, k-1, 4, rows)


def residual(k, settings, copies):
    """A tight k+1-step comparison for the remaining successful-cell rewards."""
    if k < 1 or not 0 < 2*copies <= settings:
        raise ValueError("invalid residue case")
    whole = (1 << settings)-1
    s, t = (1 << copies)-1, (1 << (2*copies))-1
    # Low-order bits are A,B,P,Q in order. The first two active
    # indicators sum to one, as do the next two.
    rows = [(6, s), (10, whole ^ s), (3, t), (2, whole ^ t), (0, whole)]
    for word, active in ((6, whole), (10, 0), (3, whole), (2, 0), (2, whole), (1, whole)):
        rows.extend([(word, active)]*2)
    return _tag(settings, k-1, 4, rows)
