"""Maximum-order local communication at winner resolution one.

Compare all reports across the different placements of the two
exceptional tests, all root answers and every affordable count table.
"""

from __future__ import annotations

import argparse
from itertools import product
from math import comb

if __package__:
    from .named import background, checked, require
    from .product import flags, grids, masks, parity, positions, powerset
else:
    from named import background, checked, require
    from product import flags, grids, masks, parity, positions, powerset


# Paired positions i and i+4 are the two complementary halves.
def vector(*swap):
    return 15 ^ sum(17 << i for i in swap)


A0, A1, A2 = vector(), vector(0, 1), vector(0, 2)
B0, B1, T = vector(0), vector(1), 85


def context(size, i, j, switched):
    cols = [A0] * size + [B0] * size + [T]
    cols[i] = A2 if switched else A1
    cols[size + j] = B1
    row = tuple(sum(((c >> q) & 1) << t for t, c in enumerate(cols)) for q in range(8))
    require(len(set(row)) == 8, "alias")
    return row


def design(h, p, size):
    t = h - 2
    require(t >= 1 and p > t and size >= 2, "dimensions")
    selectors = masks(p, t)
    b = max(h + 2, (len(selectors) - 1).bit_length() + 1)
    depth = size * 2 + 1
    top = p + depth
    m = top + b
    common = background(p, t, depth, b)
    tags = [x for x in range(1 << b) if parity(x)][: len(selectors)]

    def build(i, j, switched):
        words = common.copy()
        for pos, sel in enumerate(selectors):
            tag = tags[pos]
            active = set(context(size, i, j, pos == switched))
            for sub in powerset(list(positions(sel)), t):
                opt = flags(sub)
                use = parity(opt) == parity(sel)
                if use:
                    part = sorted(active)
                else:
                    part = (x for x in range(1 << depth) if x not in active)
                words.extend(opt | (y << p) | (tag << top) for y in part)
        return words

    return m, selectors, build


def run(h, p, size):
    m, pool, build = design(h, p, size)
    report = None
    seen = set()
    for i, j in product(range(size), repeat=2):
        plain = build(i, j, None)
        pc, pa, pw, _, pq = grids(plain, m, h, 1)
        require(max(pq)[0] == 2, "uniform score", i, j)
        if report is None:
            report = (pc, pw)
        require(report == (pc, pw), "public placement")
        for pos, alpha in enumerate(pool):
            words = build(i, j, pos)
            a, b, w, _, q = grids(words, m, h, 1)
            require(report == (a, w), "public flip")
            require(max(q)[0] == 4, "defect score", i, j, pos)
            field = alpha | (1 << (p + i)) | (1 << (p + size + j))
            require({x for x in b if b[x] != pa[x]} == {field}, "pivotal field")
            require(sorted(b[field]) == sorted(pa[field]), "fixed profile")
            # Compare by a single changed option on the selected tag.
            x = set(plain)
            y = set(words)
            toggle = alpha & -alpha
            require({v ^ toggle for v in x - y} == y - x, "single change")
            seen.add(field)
    require(len(seen) == len(pw) == comb(p, h - 2) * size**2, "fields")
    return {
        "h": h,
        "options": p,
        "group_size": size,
        "selectors": len(pool),
        "width": m,
        "names": len(plain),
        "placements": size**2,
        "fields": len(seen),
        "affordable_full": len(pa),
        "scores": [2, 4],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    checked(
        __file__,
        {"examples": [run(*case) for case in ((3, 2, 2), (3, 3, 3), (4, 3, 2))]},
        args.check,
    )


if __name__ == "__main__":
    main()
