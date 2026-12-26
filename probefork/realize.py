"""Compile binary counterexamples into equal-area aperture masks or stuck-wire circuits.

This explicit construction is for realizability tests. The study generators
sample new physical geometries and never call this module.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from itertools import combinations, product
import json

from .core import Table, Panel
from .generate import Family
from .hierarchy import COLUMNS

# Bit w of each integer indicates presence of a full response word w.
# The optional test is the high bit. Counts and orientation are checked by
# independent enumeration in tools/extrema.
SUPPORTS = {
    "feature-tie": (5, 6756122, 5969702),
    "regret": (5, 2249810405, 2250596825),
    "gap": (5, 3458189184, 3348090384),
    "joint": (5, 3894318976, 3784220176),
    "roots": (5, 3292963369, 3293159974),
    "six": (6, 2452219244218237078, 2452219437491765353),
    "benefit": (6, 4629713155826723945, 4629712962553195670),
    "six-roots": (6, 6829711367870825, 6829518094342550),
}
# These examples need a specific row alignment. They name
# every diagnosable row identically on every fixed subset under both arms.
IDENTITIES = {
    "same-rows": (22, (3095754, 3395340, 3944448, 4178160, 4194048, 3844774, 3839321)),
    "same-rows-seven": (22, (4190208, 130, 2748330, 4016830, 82050, 1445698, 3251312, 2566437)),
    "same-rows-wide": (
        22,
        (4067264, 4190208, 2750, 2744490, 4018050, 65, 1490813, 3251442, 2566567),
    ),
    "same-rows-narrow": (22, (4067264, 4190208, 130, 4059050, 2706110, 3251312, 2566437)),
}
# On the pooled pair all single-device forced counts agree at every
# budget. On the second pair the left arm always finishes in four tests.
POOLED = {
    "pooled": (24, (15945702, 16547064, 12611712, 8421120, 16744448, 7006805, 10131125)),
    "pooled-perfect": (16, (64510, 33784, 58144, 64960, 65024, 45165, 21397)),
}
# Other named matches. The ratio attains two at minimum width.
# The seven-test witness forces different starts at order two only.
NAMED = {
    **IDENTITIES,
    "ratio": (30, (638186392, 946740766, 1066377184, 1072700416, 1073733632, 357390677, 725796557)),
    "different-starts": (
        38,
        (
            168435331992,
            273906925566,
            154721139936,
            274745671424,
            240520249344,
            274875809792,
            97263135316,
            178833218220,
        ),
    ),
    # Even the histogram of the entire vector of fixed diagnoses jointly
    # with any one reading agrees. The index of the changed test is last.
    "fixed-value": (
        34, (13743895338, 972, 13891534896, 17116954608, 4291019760,
             16106142768, 11453246086, 11430963529),
    ),
    "fixed-opening": (
        34, (3485666533, 13753332522, 15372, 16156459056, 17115922416,
             17179607088, 3288072240, 11453246134, 11453158777),
    ),
    **POOLED,
}
SEEDS = (
    "information",
    "frontier",
    "opening",
    "switch",
    "spectrum",
    *SUPPORTS,
    *NAMED,
    "high-starts",
)


def _decode(width, support):
    old = 1 << (width - 1)
    words = [x + e for x in range(old) for e in (0, old) if (support >> (x + e)) & 1]
    return Table(
        len(words),
        tuple(sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(width)),
    )


def seed(name):
    """Response tables with row identities aligned on the common old menu."""
    if name == "high-starts":
        from .implicit import explicit_starts

        joint = explicit_starts()
        return tuple(Table(joint.n, (*joint.columns[:-3], c)) for c in joint.columns[-3:-1])
    if name in NAMED:
        n, columns = NAMED[name]
        return tuple(Table(n, (*columns[:-2], col)) for col in columns[-2:])
    if name == "information":
        old = (52506, 65068, 61488, 65472)
        return Table(16, (*old, 43673)), Table(16, (*old, 43670))
    if name in ("switch", "spectrum"):
        n = 16 if name == "switch" else 10
        cols = COLUMNS[n]
        return Table(n, (*cols[:4], cols[4])), Table(n, (*cols[:4], cols[5]))
    if name not in SUPPORTS:
        raise ValueError("unknown finite construction")
    m, a, b = SUPPORTS[name]
    return _decode(m, a), _decode(m, b)


def _control(a):
    """Same marginal as the upgrade, constant within every original class."""
    old = Table(a.n, a.columns[:-1])
    target = a.columns[-1].bit_count()
    used = set(old.columns) | {old.full ^ c for c in old.columns}
    blocks = old.blocks
    capacity = sorted((s.bit_count() for s in blocks), reverse=True)
    for size in range(1, len(blocks)):
        if sum(capacity[:size]) < target:
            continue
        for subset in combinations(blocks, size):
            code = sum(subset)
            if code.bit_count() == target and code not in used:
                return code
    raise ValueError("no valid control")


EXTRA = ("00000", "01100", "00011", "01011", "10010", "11010", "11001", "10101")


def _cells(size):
    """A balanced eight-leaf extension. The original rows have tag zero."""
    a, b = seed("information")
    control = _control(a)
    tags = (size - 2).bit_length()
    layers = size - 2
    n = 8 * size
    # One bit column per binary digit of the group label, inserted before e.
    tag_columns = tuple(
        sum((255 << (16 + 8 * i)) for i in range(layers) if (i + 1) >> j & 1) for j in range(tags)
    )
    pattern = [sum(int(row[j]) << i for i, row in enumerate(EXTRA)) for j in range(5)]
    tile = sum(1 << (16 + 8 * i) for i in range(layers))

    def extend(t):
        c = [v | (tile * u) for v, u in zip(t.columns, pattern, strict=True)]
        return Table(n, (*c[:-1], *tag_columns, c[-1]))

    return extend(a), extend(b), control | tile * pattern[0]


def minimum_width(order: int, cell_size: int) -> int:
    """Fewest binary tests permitting an adaptive gap for list size r at k+1."""
    if type(order) is not int or order < 2 or type(cell_size) is not int or cell_size < 2:
        raise ValueError("order and cell size must be integers at least two")
    return order + 1 + (cell_size + 1).bit_length()


def _word_set(r, bits, arm):
    """Pack an order-two construction into tag slices of the binary cube."""
    if r % 4 == 1:
        # Complement within the *entire* cube. Each leaf has capacity L.
        full = set(product((0, 1), repeat=5 + bits))
        return full.difference(_word_set((4 << bits) - r, bits, arm))
    first = (0,) * bits
    last = (1,) * bits
    rows = {row + first for row in seed("information")[arm].rows()}
    base = 2 + (r - 2) % 4
    if base == 3:
        rows.update(tuple(map(int, w)) + last for w in EXTRA)
    elif base == 4:
        for a, b, e in product((0, 1), repeat=3):
            rows.add((a, b, 0, 0, e) + last)
            rows.add((a, b, 1, 1, e) + (last if b else first))
    # Full slices add four words to every three-test leaf on the original
    # coordinates. The two partial slices have opposite tag bits.
    count = (r - base) // 4
    for tag in range(1, count + 1):
        suffix = tuple((tag >> i) & 1 for i in range(bits))
        rows.update(w + suffix for w in product((0, 1), repeat=5))
    return rows


def packed_seed(cell_size: int, bits: int | None = None) -> tuple[Table, Table]:
    """Order-two frontier at 5+bits tests. Extra width may include unused bits."""
    needed = minimum_width(2, cell_size) - 5
    if bits is None:
        bits = needed
    if type(bits) is not int or not needed <= bits <= 12:
        raise ValueError(f"explicit expansion needs between {needed} and 12 tag bits")

    def build(arm):
        # Sort by old responses and put the changing test last. The labeled
        # old projections are identical even in the complemented construction.
        words = _word_set(cell_size, bits, arm)
        rows = sorted(w[:4] + w[5:] + w[4:5] for w in words)
        return Table(
            len(rows),
            tuple(sum(x << i for i, x in enumerate(col)) for col in zip(*rows, strict=True)),
        )

    return build(0), build(1)


def _opening(k):
    """Move x to the final sensor slot and include a balanced, class-constant control."""
    from .openings import tables

    a, b = tables(k)
    old = Table(a.n, a.columns[1:])
    target = a.columns[0].bit_count()
    small = [g for g in old.blocks if g.bit_count() == 1]
    double = [g for g in old.blocks if g.bit_count() == 2]
    avoid = set(old.columns) | {old.full ^ c for c in old.columns}
    # All old blocks have size one or two. At most 2m distinct proposals
    # can coincide with existing tests or their complements.
    for d in range(min(len(double), target // 2), -1, -1):
        s = target - 2 * d
        if s > len(small):
            continue
        for pairs in combinations(double, d):
            covered = sum(pairs)
            for singletons in combinations(small, s):
                control = covered | sum(singletons)
                if control not in avoid:
                    return Table(a.n, (*old.columns, a.columns[0], b.columns[0], control))
    raise ValueError("no resolution-preserving control")


def construction(name="information", order=None, *, cell_size=2):
    """Old columns followed by alternatives A, B, control, in that order."""
    if (
        type(cell_size) is not int
        or cell_size < 2
        or (name not in {"information", "frontier"} and cell_size != 2)
    ):
        raise ValueError("only information and frontier accept cell sizes other than two")
    if name == "high-starts":
        from .implicit import explicit_starts

        return explicit_starts(3 if order is None else order)
    if name == "opening":
        return _opening(2 if order is None else order)
    if name == "information":
        a, b, control = _cells(cell_size)
        k = 2
    elif name == "frontier":
        a, b = packed_seed(cell_size)
        control = a.columns[0] ^ a.columns[1]
        k = 2
    else:
        a, b = seed(name)
        control = _control(a)
        k = 2 if name in NAMED else a.m - 3
    if a.columns[:-1] != b.columns[:-1] or a.n != b.n:
        raise ValueError("unaligned pair")
    if order is None:
        order = k
    if type(order) is not int or not k <= order <= 12:
        raise ValueError(f"use an order between {k} and 12")
    d = order - k
    copies = 1 << d
    replicate = sum(1 << (a.n * z) for z in range(copies))
    bits = [sum(a.full << (a.n * z) for z in range(copies) if z >> j & 1) for j in range(d)]
    parity = sum(a.full << (a.n * z) for z in range(copies) if z.bit_count() % 2)
    old = [c * replicate for c in a.columns[:-1]]
    extra = [x * replicate ^ parity for x in (a.columns[-1], b.columns[-1], control)]
    if name == "fixed-opening" and d:
        # A parity lift alone creates a common optimal first purchase.
        # Give two new names a private identifying code for each nonzero
        # codeword. Both have all tags zero, marker one and e=1. These
        # names are distinguishable on old tests, so the control can also
        # read one on them without altering the original resolution.
        offset = a.n * copies
        pair = sum(3 << (2*i) for i in range(copies - 1))
        at_57 = pair // 3
        at_58 = 2 * at_57
        for j in range(len(old)):
            extra_sites = at_57 * (((57 | 64) >> j) & 1) | at_58 * (((58 | 64) >> j) & 1)
            old[j] |= extra_sites << offset
        codes = [sum(3 << (offset + 2*(z-1)) for z in range(1, copies) if z >> j & 1)
                 for j in range(d)]
        return Table(offset + 2*(copies-1), tuple(old + bits + codes + [
            x | (pair << offset) for x in extra
        ]))
    return Table(a.n * copies, tuple(old + bits + extra))


def circuit(table: Table):
    """One buffer per possible fault, a parity checker and a reference pin."""
    n = table.n
    width = n + 2
    gates = [["and", i, n] for i in range(n)]
    # A balanced parity network also bounds transient switching during
    # zero-delay Verilog simulation of large, simultaneous input changes.
    wires = [*range(width, width + n), n + 1]
    while len(wires) > 1:
        paired = []
        for i in range(1, len(wires), 2):
            gates.append(["xor", wires[i - 1], wires[i]])
            paired.append(width + len(gates) - 1)
        wires = paired + wires[-1:] if len(wires) % 2 else paired
    out = wires[0]
    chip = dict(inputs=width, gates=gates, out=out)
    faults = [dict(site=width + i, stuck=0) for i in range(n)]
    probes = [
        dict(wire=out, vector=c | (1 << n) | ((c.bit_count() & 1) << (n + 1)))
        for c in table.columns
    ]
    return dict(domain="circuit", apparatus=chip, hypotheses=faults), probes


@cache
def _dictionary():
    return json.loads(files("probefork").joinpath("data", "apertures.json").read_text())


def aperture(table: Table):
    """Embed a joint table in the same five-by-five plate for every row."""
    book = _dictionary()
    if not 4 <= table.m <= len(book["probes"]):
        raise ValueError("use the grating design for larger menus")
    ordinary = table.m - 3
    detections = book["probes"][:ordinary] + book["probes"][-3:]
    grid = list(product(range(-2, 3), repeat=2))
    masks = []
    for row in table.rows():
        wire = sum(v << j for j, v in enumerate(row[:ordinary]))
        extra = sum(v << j for j, v in enumerate(row[-3:], len(book["probes"]) - 3))
        masks.append(dict(sites=[[*grid[q], 1] for q in book["sites"][wire | extra]]))
    return dict(domain="optics", apparatus=dict(radius=2, period=4), hypotheses=masks), detections


# A quarter turn of offset contributes -i. Field coefficients are
# 0, 2, -2i, 1-3i, 2i, 1+3i, -3+i and 4, in lexicographic bit order.
PHASES = (
    (0, 0, 2, 2),
    (0, 0, 0, 2),
    (1, 1, 0, 2),
    (0, 1, 1, 1),
    (3, 3, 0, 2),
    (0, 3, 3, 3),
    (2, 2, 2, 3),
    (0, 0, 0, 0),
)


def grating(table: Table):
    """Compile arbitrary widths with four non-overlapping stripes per pixel."""
    m = table.m - 2
    period = 1 << max(2, (m - 1).bit_length())
    cut = 5 * period**2
    probes = [dict(u=1, v=j, ref=[0, 0], cut=cut) for j in range(m - 1)]
    probes.extend(
        dict(u=1, v=m - 1, ref=[x, y], cut=cut) for x, y in ((0, period), (0, -period), (period, 0))
    )
    masks = []
    for row in table.rows():
        codes = [7 * bit for bit in row[:-3]]
        codes.append(4 * row[-3] + 2 * row[-2] + row[-1])
        sites = []
        for j, code in enumerate(codes):
            for i, phase in enumerate(PHASES[code]):
                start = (4 * j + i) * period
                offset = phase * (period // 4)
                sites.extend([start + (offset - j * y) % period, y, 1] for y in range(period))
        masks.append(dict(sites=sites))
    setup = dict(period=period, geometry="grating", stripes=4 * m)
    return dict(domain="optics", apparatus=setup, hypotheses=masks), probes


def realize(table: Table, device="aperture"):
    """Reconstruct and check one strict family. All rows must be realizable as supplied."""
    if device not in ("aperture", "circuit", "grating") or table.m < 4:
        raise ValueError("unknown device or incomplete family")
    spec, probes = {"aperture": aperture, "grating": grating, "circuit": circuit}[device](table)
    slot = table.m - 3
    base = Panel.from_dict(dict(**spec, probes=probes[:slot], invert=[0] * slot))
    arms = {
        key: [probe, 0]
        for key, probe in zip(("left", "right", "control"), probes[slot:], strict=True)
    }
    family = Family.from_dict(dict(base=base.as_dict(), arms=arms, slot=slot))
    family.check()
    for index, p in enumerate((family.left, family.right, family.control), slot):
        if p.compile() != Table(table.n, (*table.columns[:slot], table.columns[index])):
            raise ValueError("construction failed")
    return family
