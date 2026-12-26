"""Attain the sharp 1/k relative loss with complementary pairs of options."""

import argparse
from math import comb

if __package__:
    from .conflict import common, costs, instrument
    from .named import checked, named_batch, require
    from .product import columns, flags, grids, masks, powerset
else:
    from conflict import common, costs, instrument
    from named import checked, named_batch, require
    from product import columns, flags, grids, masks, powerset


def pack(t, p):
    if t == 1:
        return [(i, i + 1) for i in range(0, p - 1, 2)]
    u, z = p // 4, (p - 1) // 2
    require(u >= t - 1 and z > u, "packing")
    selectors = masks(p, t)
    index = {sel: i for i, sel in enumerate(selectors)}
    coverage = 0
    used = set()
    result = []
    for origin in range(p):
        for bits in masks(u - 1, t - 2):
            local = (bits << 1) | 1
            shifted = local << origin
            core = (shifted % (1 << p)) | (shifted >> p)
            for d in range(u, z, 2):
                left = core | (1 << ((origin + d) % p))
                right = core | (1 << ((origin + d + 1) % p))
                require(left not in used and right not in used and left != right, "reuse")
                used.update((left, right))
                coverage |= core
                result.append((index[left], index[right]))
    require(coverage == (1 << p) - 1, "uncovered")
    require(len(result) == p * comb(u - 1, t - 2) * ((z - u + 1) // 2), "number")
    return result


def run(h, r, p, simple):
    n, t = r + 1, h - r - 1
    b, selectors, support = instrument(h, r, p, simple)
    pairs = pack(t, p)
    k = len(pairs)
    m = p + n + b
    base = support(0)
    mass, price = costs(h, r, p, b, simple)
    require(k >= 3, "test strictly suboptimal shared edges")

    normal = flags(v for _, v in pairs)
    unused = ((1 << len(selectors)) - 1) ^ flags(x for pair in pairs for x in pair)
    roots, tables = [], []
    c0, a0, w0, _, _ = grids(base, m, h, r)
    for i, (u, v) in enumerate(pairs):
        d = normal ^ (1 << u) ^ (1 << v)
        if i == 0:
            d |= unused
        words = support(d)
        require(named_batch(m, base, words, p) is None, "fixed names", i)
        c, a, w, _, q = grids(words, m, h, r)
        require(c == c0 and w == w0, "common reports")
        require(all(sorted(a[j]) == sorted(a0[j]) for j in a), "profiles")
        require(max(q) == (1 << n, -price), "known optimum")
        if t > 1:
            require(q[:p] == [max(q)] * p, "core openings")
        roots.append(q)
        tables.append(columns(m, words))
    require(all(q == roots[0] for q in roots), "opening disagreement")
    count = 0
    for chosen in powerset(range(k), k):
        if not chosen:
            continue
        score, cost = common([tables[i] for i in chosen], len(base), h)
        targets = min(len(chosen), k - 1)
        require((score, cost) == (targets << n, -len(chosen) * price), "pooled optimum")
        count += 1
    return {
        "h": h,
        "r": r,
        "p": p,
        "width": m,
        "names": mass[0],
        "simple": simple,
        "settings": k,
        "pairs": pairs,
        "batches": 1 << m,
        "subfamilies": count,
        "price": price,
        "known": k << n,
        "pooled": (k - 1) << n,
        "forced": [(v, -j) for v, j in roots[0]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    packings = [
        [t, p, len(pack(t, p))]
        for t in range(2, 6)
        for p in range(max(5, 4 * (t - 1)), max(5, 4 * (t - 1)) + 4)
    ]
    cases = [run(3, 1, 6, True), run(3, 0, 5, False)]
    checked(__file__, {"examples": cases, "packings": packings}, args.check)


if __name__ == "__main__":
    main()
