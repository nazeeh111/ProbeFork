"""A three-class reduction. Verify all fixed batches with two exact reductions."""

from collections import Counter, defaultdict
from itertools import product

from . import Pair, differences, parity, require
from .local import D as TABLE

D, Q = 7, 2
ORDER = D + Q
ADDRESS = (1 << D) - 1
SELECTOR, JL, JG = 6, 5, 2
# The remaining positions are B=(0,1) and I=(3,4). The raw payload is z + 2v.
FLAGS, HG, TG, IND, Y, HI, HL = 16, 19, 20, 21, 22, 23, 25
E = 1 << 26
ORDINARY = E - 1


def _site(a, b, p):
    return a | (b << D) | (p << (2 * D))


def _population() -> dict[str, list[Pair]]:
    groups = defaultdict(list)

    def put(tag, w, i, changed):
        groups[tag].append((w | ((i ^ changed) * E), w | (i * E)))

    def double(tag, w, changed):
        for i in range(2):
            put(tag, w, i, changed)

    for x, p in product(range(1 << D), range(1 << Q)):
        z = p & 1
        sigma = (x >> 1) & 1
        put("P", _site(x, x, p), parity(x) ^ parity(p), True)
        if not x & (1 << SELECTOR):
            kind, j, group = "L", JL, HL
        elif not parity(x & 3):
            kind, j, group = "G", JG, HG
        else:
            kind, j, group = "W", 3 + z, HI + z
        f = parity(x & ~(1 << j)) ^ parity(p)

        # One representative per primary edge. P is already present at both ends.
        if not x & (1 << j):
            for triple in TABLE[kind][f].split():
                a, b, h = map(int, triple)
                w = _site(x | (a << j), x | (b << j), p) | (h << group)
                if kind == "G":
                    w |= f << TG
                double("D_" + kind, w, True)
                if kind == "W" and sigma == z:
                    double("completion", w ^ (1 << JG) ^ (1 << (D + JG)), True)

        mate = x ^ (1 << JG)
        if kind == "G":
            marker = z ^ sigma
            w = _site(x, mate, p) | ((1 - f) << HG) | (f << TG) | (1 << IND) | (marker << Y)
            double("E", w, False)
            for i in range(2):
                shifted = w ^ (1 << (i * D + marker))
                put("R", shifted | (7 << FLAGS), i, False)
        if kind == "W" and sigma == z:
            for side in (HG, TG):
                w = _site(x, mate, p) | (1 << side)
                double("flag_changed", w | (1 << FLAGS), True)
                double("flag_unchanged", w | (3 << FLAGS), False)
    return dict(groups)


def _sites(rows: list[Pair]) -> tuple[Counter, Counter]:
    a, b = zip(*rows)
    require(len(set(a)) == len(set(b)) == len(rows), "duplicate complete word")
    sites = (Counter(), Counter())
    for x, y in rows:
        require(x ^ y in (0, E), "changed ordinary reading")
        sites[int(x != y)][x & ORDINARY] += 1
    require(not (sites[0].keys() & sites[1].keys()), "inconsistent site color")
    require(all(m in (1, 2) for part in sites for m in part.values()), "site multiplicity")
    return sites


def _named(sites: tuple[Counter, Counter]) -> int:
    # For each singleton u, seek a doubleton of its own color in every interval
    # [u,v] with opposite endpoint v. A doubleton endpoint witnesses itself.
    checked = 0
    for color in (0, 1):
        own, other = sites[color], sites[1 - color]
        doubles = [x for x, size in own.items() if size == 2]
        full = (1 << len(doubles)) - 1
        columns = []
        for j in range(ORDINARY.bit_length()):
            ones = sum(1 << i for i, w in enumerate(doubles) if (w >> j) & 1)
            columns.append((full ^ ones, ones))
        for u, size in own.items():
            if size == 2:
                continue
            agree = [col[(u >> j) & 1] for j, col in enumerate(columns)]
            for v in other:
                common = ORDINARY ^ (u ^ v)
                possible = full
                while common and possible:
                    bit = common & -common
                    possible &= agree[bit.bit_length() - 1]
                    common ^= bit
                if not possible:
                    raise AssertionError(f"missing doubleton of color {color} between {u} and {v}")
                checked += 1
    return checked


def _parity_pairs(groups, sites) -> int:
    # A missing raw bit pairs all P rows with opposite e and identical selected bits.
    p_rows = {b & ORDINARY: b // E for _, b in groups["P"]}
    singles = {w for w, size in sites[1].items() if size == 1}
    require(singles == p_rows.keys() and len(singles) == 1 << ORDER, "changed singleton set")
    flips = [(1 << j) | (1 << (j + D)) for j in range(D)]
    flips.extend(1 << (2 * D + j) for j in range(Q))
    for w, i in p_rows.items():
        require(w >> FLAGS == 0, "P extra readings")
        require((w & ADDRESS) == ((w >> D) & ADDRESS), "P copies")
        for flip in flips:
            require(p_rows[w ^ flip] == 1 - i, "unmeasured coordinate did not pair P")
    return len(p_rows) * len(flips) // 2


def _candidates():
    # On the high class, both copies of coordinates 5 and 6 agree and h_L=0.
    # Representatives always take the first copy there and omit h_L.
    fixed = E | (3 << (2 * D)) | (1 << JL) | (1 << SELECTOR)
    for choices in product((1, 2, 3), repeat=5):
        if choices[JG] == 3 or choices[0] == choices[1] == 3:
            continue
        mask = fixed
        for j, c in enumerate(choices):
            mask |= (c & 1) << j
            mask |= (c >> 1) << (D + j)
        for side, y, tags in product((0, 1 << HG, 1 << TG), range(2), range(4)):
            yield mask | side | (y << Y) | (tags << HI)


def _profiles(groups, sites, rows) -> dict:
    # Once a copy of every address coordinate and all p have been bought, a
    # profile can change only in cells meeting both P and R. Verify the facts
    # used to eliminate masks and the repeated columns used in grouping.
    r_sites = {b & ORDINARY for _, b in groups["R"]}
    require(r_sites == {w for w, m in sites[0].items() if m == 1}, "unchanged singleton set")
    for w in r_sites:
        delta = (w ^ (w >> D)) & ADDRESS
        require(delta in ((1 << JG) | 1, (1 << JG) | 2), "R displacement")
        require((w >> FLAGS) & 7 == 7 and (w >> IND) & 1, "R flags or indicator")
        require((w >> HG) & 3 in (1, 2), "R side bits")
        require(bool(w & (1 << SELECTOR)), "R class")
    high = []
    for a, b in rows:
        require(((a ^ (a >> D)) >> SELECTOR) & 1 == 0, "selector copies")
        if a & (1 << SELECTOR):
            require(((a ^ (a >> D)) >> JL) & 1 == 0, "inactive primary")
            require(not a & (1 << HL), "inactive group")
            high.append((a, b))

    masks = set(_candidates())
    expected = 2 * (3**2 - 1) * 3**2 * 3 * 2 * 4
    require(len(masks) == expected, "candidate mask coverage")
    a, b = zip(*high)
    for mask in masks:
        ca = Counter(w & mask for w in a)
        cb = Counter(w & mask for w in b)
        if sorted(ca.values()) != sorted(cb.values()):
            raise AssertionError(f"fixed profile at batch {mask}")

    full = 3**D * (E >> (2 * D + Q))
    grouped = len(masks) * (3**2 * 2)
    return {
        "identical_by_row_without_e": E,
        "labeled_by_parity_with_e": E - full,
        "profile_by_separated_singletons_with_e": full - grouped,
        "profile_by_projection_with_e": grouped,
        "projected_representatives": len(masks),
        "rows_in_projected_class": len(high),
        "total_batches": 2 * E,
    }


def _strategy(rows):
    # Read e, the associated copy, then two payload or two marker readings.
    scores = []
    for menu in (0, 1):
        counter = Counter()
        for pair in rows:
            word = pair[menu]
            i = word // E
            x = (word >> (i * D)) & ADDRESS
            if x & (1 << SELECTOR):
                last = (word >> TG) & 1, (word >> Y) & 1
            else:
                last = (word >> (2 * D)) & 3
            counter[i, x, last] += 1
        scores.append(sum(m == 1 for m in counter.values()))
    return scores


def _controls(groups, rows):
    broken = {
        "missing_W_completion": (
            [row for tag, part in groups.items() if tag != "completion" for row in part],
            E | (3 << (2 * D)) | ADDRESS,
            1,
        ),
        "missing_unchanged_flag_pairs": (
            [row for tag, part in groups.items() if tag != "flag_unchanged" for row in part],
            (2 * E - 1) ^ (1 << D) ^ (6 << FLAGS) ^ (1 << IND),
            2,
        ),
        "single_P_label_restored": (
            [(a, a) if (a, b) == groups["P"][0] else (a, b) for a, b in rows],
            E,
            0,
        ),
    }
    for name, (mutant, mask, failure) in broken.items():
        require(differences(mutant, mask)[failure], f"{name} control inactive")
        require(not differences(rows, mask)[failure], f"{name} repair failed")
    return {name: mask for name, (_, mask, _) in broken.items()}


def inspect_population() -> dict:
    groups = _population()
    base = [row for tag in ("P", "D_L", "D_G", "D_W", "E", "R") for row in groups[tag]]
    rows = [row for part in groups.values() for row in part]
    sites = _sites(rows)
    return {
        "order": ORDER,
        "width": E.bit_length(),
        "base": len(base),
        "completed": len(rows),
        "rows_by_group": {tag: len(part) for tag, part in groups.items()},
        "strategy_AB_base": _strategy(base),
        "strategy_AB_completed": _strategy(rows),
        "opposite_endpoint_tests": _named(sites),
        "P_parity_pairs": _parity_pairs(groups, sites),
        "batch_coverage": _profiles(groups, sites, rows),
        "negative_batch_masks": _controls(groups, rows),
    }
