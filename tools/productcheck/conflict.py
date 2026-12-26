"""Exact minimal conflicts. Check every fixed subset and all subfamilies."""

from __future__ import annotations

import argparse
from functools import cache
from math import comb

if __package__:
    from .named import aligned, background, checked, labels, named_batch, require
    from .product import columns, flags, grids, masks, parity, positions, powerset
else:
    from named import aligned, background, checked, labels, named_batch, require
    from product import columns, flags, grids, masks, parity, positions, powerset


def common(tables, rows, h):
    """Solve all adaptive policies, including stopping at any history.

    Each arm's names occupy a separate lane of one integer. Purchases
    split every lane by the same test and stopping is scored separately
    in each lane. Never disclose a lane to the controller.
    """
    k = len(tables)
    cuts = tuple(sum(tables[i][j] << (i * rows) for i in range(k)) for j in range(len(tables[0])))
    lanes = tuple(((1 << rows) - 1) << (i * rows) for i in range(k))

    @cache
    def solve(live, left):
        best = (sum((live & lane).bit_count() == 1 for lane in lanes), 0)
        if not left:
            return best
        cost = live.bit_count()
        for col in cuts:
            a, b = live & col, live & ~col
            if not a or not b:
                continue
            x, y = solve(a, left - 1), solve(b, left - 1)
            best = max(best, (x[0] + y[0], x[1] + y[1] - cost))
        return best

    result = solve((1 << (k * rows)) - 1, h)
    solve.cache_clear()
    return result


def instrument(h, r, p, simple=False):
    n, t = r + 1, h - r - 1
    require(p >= t + 2, "too few options")
    selectors = masks(p, t)
    if simple:
        require(t == 1, "one-option control")
        b, nearby = labels(h, len(selectors), separated=True)
        tags = [(0, z) for (z,) in nearby]
    else:
        b, tags = labels(h, len(selectors), True)
    names = background(p, t, n, b)
    for sel, group in zip(selectors, tags, strict=True):
        for c, tag in enumerate(group):
            for sub in powerset(list(positions(sel)), t):
                x = flags(sub)
                if c == 0 and x != sel:
                    continue
                for y in range(1 << n):
                    if not c or parity(x) ^ parity(y) == (0 if simple else parity(sel)):
                        names.append(x | (y << p) | (tag << (p + n)))

    def support(d):
        move = [((d >> i) & 1) << p for i in range(len(selectors))]
        if simple:
            moved = aligned(names, p + n, b, nearby, move)
            # Each zero-tag baseline name with its unique positive
            # option can be aligned independently of the background.
            for a, word in enumerate(names):
                if not (word >> (p + n)) and word % (1 << p):
                    moved[a] ^= move[(word % (1 << p)).bit_length() - 1]
            return moved
        return aligned(names, p + n, b, tags, move)

    return b, selectors, support


def costs(h, r, p, b, simple):
    n, t = r + 1, h - r - 1
    mass = []
    for u in range(t):
        bg = sum(comb(p - u, q) for q in range(t - u)) << (b - 1)
        local = comb(p - u, t - u) * (1 + (1 if simple else 3) * (1 << (t - u - 1)))
        mass.append((bg + local) << n)
    value = sum(mass[min(i, t - 1)] for i in range(h))
    return mass, value


def run(h, r, p, simple=False):
    n, t = r + 1, h - r - 1
    b, selectors, support = instrument(h, r, p, simple)
    m = b + p + n
    mass, price = costs(h, r, p, b, simple)
    nonanchors = [i for i, sel in enumerate(selectors) if sel & 1 == 0]
    k = len(nonanchors)
    require(k == comb(p - 1, t), "nonanchors")
    anchor = flags(i for i, sel in enumerate(selectors) if sel & 1)
    base = support(0)
    require(len(base) == mass[0], "population")

    d0, z0, w0, _, q0 = grids(base, m, h, r)
    fields = tuple(sel | (((1 << n) - 1) << p) for sel in selectors)
    require(max(q0)[0] == 1 << r, "zero setting")
    require((set(w0) > set(fields)) == simple, "extra fixed batches")
    require(set(fields) <= set(w0), "missing fixed batch")

    def compare(d):
        words = support(d)
        require(named_batch(m, base, words, p) is None, "fixed names", d)
        c, full, wins, _, q = grids(words, m, h, r)
        require(c == d0 and wins == w0, "public")
        changed = {i for i in full if z0[i] != full[i]}
        require(changed == {fields[i] for i in positions(d)}, "tables", d)
        require(all(sorted(full[i]) == sorted(z0[i]) for i in changed), "profiles")
        return words, q

    for i in range(len(selectors)):
        _, q = compare(1 << i)
        require(max(q)[0] == 1 << n, "single switch", i)

    forced = []
    tables = []
    for i in nonanchors:
        ref, q = compare(anchor | (1 << i))
        forced.append(q)
        tables.append(columns(m, ref))
    require(all(q == forced[0] for q in forced), "inconsistent first action values")
    q = forced[0]
    require(max(q) == (1 << n, -price), "cost")
    require(q[p : p + n] == [(1 << n, -price - mass[0] + mass[-1])] * n, "context price")
    if not simple:
        require(q[p + n :] == [(0, -mass[0])] * b, "tag price")
    if t > 1:
        require(q[1:p] == [(1 << n, -price)] * (p - 1), "option price")

    total = (2 * k - 1) << r
    for chosen in powerset(range(k), k):
        if chosen:
            v = common([tables[i] for i in chosen], mass[0], h)
            size = len(chosen)
            want = (size << n) if size < k else total
            require(v == (want, -size * price), "common tree", chosen, v, want)

    return {
        "h": h,
        "r": r,
        "simple": simple,
        "options": p,
        "width": m,
        "names": len(base),
        "selectors": len(selectors),
        "settings": k,
        "all_batches": 1 << m,
        "nonempty_subfamilies": (1 << k) - 1,
        "pooled_count": total,
        "known_count": k << n,
        "price": price,
        "mass": mass,
        "forced": [[value, -negative] for value, negative in q],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    examples = [
        run(*case) for case in ((3, 1, 4), (3, 0, 4), (4, 2, 4), (3, 1, 4, True), (4, 2, 4, True))
    ]
    checked(__file__, {"examples": examples}, args.check)


if __name__ == "__main__":
    main()
