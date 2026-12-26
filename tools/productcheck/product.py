"""Check the many-field construction with unrestricted adaptive trees.

From this directory run python -BS product.py --check. Python 3.11+.
Each integer column encodes the names returning one. Full words use
little-endian test order. No package or production oracle is imported.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from itertools import chain, combinations, product
from pathlib import Path


def require(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def flags(ids):
    return sum(1 << j for j in ids)


def powerset(ids, upto):
    return chain.from_iterable(combinations(ids, s) for s in range(upto + 1))


def parity(x):
    return x.bit_count() % 2


def masks(p, t):
    return tuple(map(flags, combinations(range(p), t)))


def repeat(word, n, k):
    return sum(word << (n * i) for i in range(k))


def vectors(n, k):
    """Greedily build a context set uniform on each allowed projection."""
    forms = []
    if n == 1:
        return (0,)
    for j in range(k):
        excluded = {0}
        for row in powerset(forms, n - 1):
            out = 0
            for v in row:
                out ^= v
            excluded.add(out)
        span = {0}
        for _ in range(n - 1):
            v = 1
            while any((v ^ u) in excluded for u in span):
                v += 1
            forms.append(v)
            span.update([v ^ u for u in span])
        out = 0
        for v in forms[-(n - 1) :]:
            out ^= v
        forms.append(out)
    dim = max(forms).bit_length()
    rows = set()
    for word in range(1 << dim):
        rows.add(sum(parity(v & word) << i for i, v in enumerate(forms)))
    return tuple(sorted(rows))


def original(h, r, length, pattern):
    """The first design, having n shared contexts and t groups of options."""
    n, t = r + 1, h - r - 1
    p = t * length
    axes = [range(i * length, (i + 1) * length) for i in range(t)]
    selectors = tuple(map(flags, product(*axes)))
    b = max(h + 1, (len(selectors) - 1).bit_length() + 1)
    fields = tuple(sel | (((1 << n) - 1) << p) for sel in selectors)
    words = []
    for c in range(1 << n):
        for opt in powerset(range(p), t - 1):
            words.extend(
                flags(opt) | (c << p) | (tag << (p + n)) for tag in range(1 << b) if not parity(tag)
            )
        for i, sel in enumerate(selectors):
            words.append(sel | (c << p))
            tag = 2 * i + (1 - parity(i))
            for subset in powerset(list(positions(sel)), t):
                x = flags(subset)
                if parity(x) ^ parity(c) == (pattern >> i & 1):
                    words.append(x | (c << p) | (tag << (p + n)))
    return p + n + b, fields, words


def extended(h, r, p, k, pattern, reduced=False):
    """All t-subsets of p options, K context blocks, optional polynomial form."""
    n, t = r + 1, h - r - 1
    selectors = masks(p, t)
    a = max(t, len(selectors).bit_length())
    b = a + (h + 2 if reduced else n + 2)
    fields = tuple(sel | (((1 << n) - 1) << (p + n * j)) for sel in selectors for j in range(k))
    words = []
    top = p + n * k
    if reduced:
        zero = vectors(n, k)
        special = {0: frozenset(zero)}
        for j in range(k):
            special[1 << j] = frozenset(y ^ (1 << (n * j)) for y in zero)
        universe = frozenset().union(*special.values())
    else:
        universe = range(1 << (n * k))

    repeated = tuple(repeat(w, n, k) for w in range(1 << n))
    fixed = 1 << a
    lows = tuple(map(flags, powerset(range(p), t - 1)))

    def emit(opt, y, tags):
        base = opt | (y << p)
        words.extend(base | (tag << top) for tag in tags)

    def tags(index, active):
        return tuple(
            tag
            for tag in range(index, 1 << b, 1 << a)
            if parity(tag >> a if reduced else tag) == active
        )

    if reduced:
        negative = tags(0, False)
        for opt, y in product(lows, repeated):
            emit(opt, y, negative)
    else:
        negative = tuple(tag for tag in range(1 << b) if not parity(tag))
        for opt, y in product(lows, universe):
            emit(opt, y, negative)
    for idx, sel in enumerate(selectors):
        bits = (pattern >> (idx * k)) % (1 << k)
        positive = tags(idx + 1, True)
        negative = tags(idx + 1, False)
        for w in repeated:
            emit(sel, w, (fixed,))
        for part in powerset(list(positions(sel)), t):
            opt = flags(part)
            for y in universe:
                if reduced:
                    full = y in special[bits]
                    if opt != sel:
                        emit(opt, y, negative)
                else:
                    full = all(
                        parity((y >> (n * j)) % (1 << n)) == (bits >> j & 1) for j in range(k)
                    )
                if full == (parity(opt) == parity(sel)):
                    emit(opt, y, positive)
    return top + b, fields, words


def columns(m, words):
    packed = [bytearray((len(words) + 7) // 8) for _ in range(m)]
    for i, w in enumerate(words):
        for j in positions(w):
            packed[j][i // 8] |= 1 << (i % 8)
    return tuple(int.from_bytes(b, "little") for b in packed)


def solve(n, cols, h):
    """Lexicographic optima. Test even constant and repeated purchases.

    Repeats can be replaced by stops or unused tests. Repeated and
    constant forced choices matter in the opening comparison.
    """

    @cache
    def best(alive, budget):
        if budget == 0 or alive.bit_count() <= 1:
            return (int(alive.bit_count() == 1), 0)
        return max((0, 0), *(buy(alive, budget, c) for c in cols if alive & c and alive & ~c))

    def buy(alive, budget, c):
        left = best(alive & ~c, budget - 1)
        right = best(alive & c, budget - 1)
        return left[0] + right[0], left[1] + right[1] - alive.bit_count()

    roots = [buy((1 << n) - 1, h, c) for c in cols]
    best.cache_clear()
    return roots


def cells(n, cols, ids):
    groups = [(1 << n) - 1]
    for j in ids:
        cut = cols[j]
        groups = [s & ~cut for s in groups] + [s & cut for s in groups]
    return groups


def grids(words, m, h, r, naming=False):
    n = len(words)
    require(len(set(words)) == n and min(words) >= 0 and max(words) < (1 << m), "input")
    cols = columns(m, words)
    unknown = {}
    win = {}
    flags_by_name = {}
    counts = {}
    for ids in combinations(range(m), h - 1):
        counts[flags(ids)] = tuple(g.bit_count() for g in cells(n, cols, ids))
    masks_r = tuple(map(flags, combinations(range(h), r)))
    for ids in combinations(range(m), h):
        key = flags(ids)
        groups = cells(n, cols, ids)
        ns = tuple(g.bit_count() for g in groups)
        unknown[key] = ns
        if naming:
            flags_by_name[key] = sum(g for g in groups if g.bit_count() == 1)
        singles = tuple(i for i, v in enumerate(ns) if v == 1)
        if singles:
            win[key] = tuple(Counter(v & mask for v in singles) for mask in masks_r)
    return counts, unknown, win, flags_by_name, solve(n, cols, h)


def scan(h, r, p, k, kind):
    """For every probe compare all public tables with the zero setting."""

    def build(digits):
        if kind == "one":
            return original(h, r, p, digits)
        return extended(h, r, p, k, digits, kind == "thin")

    m, fields, base = build(0)
    nfields = len(fields)
    require(nfields % k == 0 and len(set(fields)) == nfields, "field list")
    width = (h - r - 1) * p if kind == "one" else p
    d0, z0, w0, _, roots = grids(base, m, h, r)
    require(max(roots)[0] == 1 << r, "homogeneous value")
    if kind != "one":
        require(set(w0) == set(fields), "other wins")
    probes = {1 << f for f in range(nfields)}
    if nfields <= 6 and kind != "thin" and h <= 3:
        probes.update(range(1, 1 << nfields))
    if kind != "thin":
        probes.add((1 << nfields) - 1)
        probes.add(sum(1 << i for i in range(0, nfields, k)))
        probes.add((1 << k) - 1)
    opt = Counter({max(roots)[0]: 1})
    for d in sorted(probes):
        width_now, altfields, words = build(d)
        require(width_now == m and fields == altfields and len(words) == len(base), "shape")
        counts, full, winners, _, openings = grids(words, m, h, r)
        require(d0 == counts and w0 == winners, "public inputs")
        changed = {j for j in full if full[j] != z0[j]}
        require(changed == {fields[f] for f in positions(d)}, "full mismatch", d)

        if d.bit_count() == 1:
            j = width + (r + 1) * ((d.bit_length() - 1) % k)
            require(
                Counter(w & ~(1 << j) for w in base) == Counter(w & ~(1 << j) for w in words),
                "single change",
                d,
            )
        mixed = any(len({(d >> i) & 1 for i in range(j, nfields, k)}) > 1 for j in range(k))
        score = max(openings)[0]
        require(score == 1 << (r + mixed), "adaptive score", d, score)
        opt[score] += 1
    return {
        "design": kind,
        "h": h,
        "r": r,
        "parameter": p,
        "blocks": k,
        "names": len(base),
        "fields": nfields,
        "width": m,
        "batches": len(z0),
        "probes": 1 + len(probes),
        "optima": {str(v): num for v, num in opt.items()},
    }


def run():
    for args in (
        (3, 0, 2, 1, "one"),
        (3, 1, 3, 1, "one"),
        (4, 1, 2, 1, "one"),
        (3, 0, 3, 2, "dense"),
        (3, 1, 2, 2, "dense"),
        (3, 1, 2, 3, "dense"),
        (4, 0, 4, 2, "dense"),
        (4, 1, 3, 2, "dense"),
        (4, 2, 2, 2, "dense"),
        (3, 0, 3, 2, "thin"),
        (3, 1, 2, 2, "thin"),
        (4, 1, 3, 2, "thin"),
        (4, 2, 2, 2, "thin"),
    ):
        yield scan(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    receipt = list(run())
    data = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.check:
        path = Path(__file__).with_suffix(".json")
        require(path.read_text(encoding="utf-8") == data, "receipt")
        print(
            "Verified",
            sum(e["probes"] for e in receipt),
            "settings in",
            len(receipt),
            "families and",
            sum(e["fields"] for e in receipt),
            "pivotal fields.",
        )
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
