"""Recount the inclusion sequence from bank seeds.

This module shares the project's native device banks and CPython random
stream, with separate menu selection, response normalization and prices.
It does not use the placement sampler, saved decisions or planner.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, islice
from random import Random

from tools.unknowncheck.physical import distance, system

from .forest import require, word_table

FULL = 65535


def forced(columns):
    """Best count for each first test via all second-test pairs.

    Every nonempty branch can be extended to three distinct purchases
    without losing a proof, so forced counts need no stop comparison.
    """
    x, other = columns
    stacked = [u + (v << 16) for u, v in zip(x, other, strict=True)]
    sides = [(4294967295 ^ c, c) for c in stacked]
    choice = [[0, 0] for _ in range(7)]
    for i, j in combinations(range(7), 2):
        cells = []
        for left in sides[i]:
            for right in sides[j]:
                parent = left & right
                high = 0
                if parent:
                    for k, (a, b) in enumerate(sides):
                        if k == i or k == j:
                            continue
                        value = 0
                        for child in (parent & a, parent & b):
                            if ((child & FULL) | (child >> 16)).bit_count() == 1:
                                value += child.bit_count()
                        if value > high:
                            high = value
                cells.append(high)
        for bit in (0, 1):
            choice[i][bit] = max(choice[i][bit], sum(cells[2 * bit : 2 * bit + 2]))
            choice[j][bit] = max(choice[j][bit], cells[bit] + cells[bit + 2])
    return tuple(map(sum, choice))


def challenge(a, b):
    return max(a) + max(b) - max(x + y for x, y in zip(a, b, strict=True))


def menus(bank):
    regular, extra = {}, {}
    probes = bank["base"] + bank["extra"]
    for k, (probe, mask) in enumerate(zip(probes, bank["bits"], strict=True)):
        if mask in (0, FULL):
            continue
        c = min((mask, FULL ^ mask), key=lambda w: (w.bit_count(), w))
        dest = regular if k < len(bank["base"]) else extra
        dest.setdefault(c, (probe, int(c != mask)))
    if bank["domain"] == "optics":
        regular = extra | regular
    return regular, extra


def blocks(columns):
    """Refine unlabelled row sets by successive binary cuts."""
    sets = [FULL]
    for c in columns:
        new = []
        for b in sets:
            if b & c:
                new.append(b & c)
            if b & ~c:
                new.append(b & ~c)
        sets = new
    return sets


def trial(cols, x, y, p, q, ctrl):
    old = blocks(cols)
    if p not in old or q not in old:
        return ()
    changed = x ^ y
    if any(changed & block not in (0, block) for block in old):
        return ()
    if not any((x & r).bit_count() != (y & r).bit_count() for r in old):
        return ()
    # Compare signed counts within each refined multiplicity stratum.
    positive, negative = x & ~y, y & ~x
    strata = defaultdict(int)
    for part in old:
        for cell in (part & x, part & ~x):
            if cell:
                strata[cell.bit_count()] |= cell
    for group in strata.values():
        for col in (*cols, FULL):
            obs = group & col
            if (positive & obs).bit_count() != (negative & obs).bit_count():
                return ()
    return [c for c in ctrl if c not in cols and all(c & r in (0, r) for r in old)]


def candidates(regular, extra, rng):
    by_count = defaultdict(list)
    for key in extra:
        if key.bit_count() >= 3:
            by_count[key.bit_count()].append(key)
    swaps = []
    for pool in by_count.values():
        swaps.extend((u, v) for u, v in combinations(pool, 2) if (u ^ v).bit_count() == 4)
    rng.shuffle(swaps)
    for y, z in swaps:
        from_y, from_z = y & ~z, z & ~y
        group = by_count[y.bit_count()]
        diff = y ^ z
        for x in group:
            if (x & from_y).bit_count() != 1 or (x & from_z).bit_count() != 1:
                continue
            if not 4 <= (x ^ y).bit_count() <= 12:
                continue
            p = (x & from_z) | (from_y & ~x)
            q = diff ^ p
            u, v = x & ~y, y & ~x
            choices = [
                c
                for c in regular
                if c & p in (0, p)
                and c & q in (0, q)
                and (c & u).bit_count() == (c & v).bit_count()
            ]
            if len(choices) < 6 or not any(c & diff in (p, q) for c in choices):
                continue
            ctrl = [c for c in group if c & p in (0, p) and c & q in (0, q)]
            if not ctrl:
                continue
            for _ in range(3):
                cols = tuple(rng.sample(choices, k=6))
                good = trial(cols, x, y, p, q, ctrl)
                if good:
                    yield cols, x, y, z, rng.choice(good)


def materialize(bank, regular, extra, chosen, rng):
    cols, x, y, z, c = chosen
    if rng.randrange(2):
        y, z = z, y
    e = rng.randrange(7)
    flip = rng.randrange(2)
    polar = [rng.randrange(2) for _ in cols]
    base = {k: bank[k] for k in ("domain", "apparatus", "hypotheses")}
    base["probes"] = [regular[v][0] for v in cols]
    base["invert"] = [regular[v][1] ^ t for v, t in zip(cols, polar, strict=True)]
    ordinary = [v ^ (FULL * t) for v, t in zip(cols, polar, strict=True)]
    columns = {"base": ordinary}

    def selected(v):
        return [extra[v][0], extra[v][1] ^ flip]

    placement = dict(
        base=base,
        slot=e,
        alternative=selected(z),
        arms={"left": selected(x), "right": selected(y), "control": selected(c)},
    )
    for name, val in zip(("x", "y", "z", "control"), (x, y, z, c), strict=True):
        columns[name] = [*ordinary[:e], val ^ (FULL * flip), *ordinary[e:]]
    inv = {k: distance(word_table(v), len(v)) for k, v in columns.items()}
    prices = [list(forced((columns["x"], columns[t]))) for t in "yz"]
    return dict(
        columns=columns, placement=placement, invariants=inv, system=system(base), forced=prices
    )


def replay(seed, spec):
    from probefork.domains import circuit, optics

    domain = {"circuit": circuit, "optics": optics}[spec["domain"]]
    rng = Random(seed)
    bank = domain.bank(rng, 16, spec["mode"])
    gaps = []
    if bank:
        regular, extra = menus(bank)
        for chosen in islice(candidates(regular, extra, rng), 6):
            cols, x, y, z, control = chosen
            a, b = (forced(((*cols, x), (*cols, t))) for t in (y, z))
            gaps.append(challenge(a, b))
            if gaps[-1]:
                row = materialize(bank, regular, extra, chosen, rng)
                require(challenge(*row["forced"]) == gaps[-1], "serialization gap")
                return gaps, row
    return gaps, None
