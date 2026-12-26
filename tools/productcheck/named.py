"""Disjoint context blocks. Verify every local bit and every named batch.

These checks use a full binary cube indexed by the response words.
The alignment checker folds counts by unmeasured axes, comparing every
subset simultaneously for all names. No environment or planner imports.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path

if __package__:
    from .product import flags, grids, masks, parity, positions, powerset
else:
    from product import flags, grids, masks, parity, positions, powerset


def require(ok, *reason):
    if not ok:
        raise ValueError(*reason)


def color(word):
    result = 0
    for j in positions(word):
        result ^= j
    return result


def labels(h, count, quartet=False, separated=False):
    """Smallest available width, then lexicographically first color."""
    b = max(h + 2, 6 if quartet else 0)
    while True:
        pool = {}
        for word in range(1, 1 << b, 2):
            x = word ^ (1 - parity(word))
            if not separated or x.bit_count() >= 3:
                pool.setdefault(color(x), []).append(x)
        for c in sorted(pool):
            if len(pool[c]) >= count * (4 if quartet else 1):
                group = sorted(pool[c])
                if quartet:
                    reps = [x for x in group if all(x < x ^ v for v in (15, 51, 60))]
                    out = tuple(tuple(x ^ v for v in (0, 15, 51, 60)) for x in reps[:count])
                    flat = tuple(x for g in out for x in g)
                    require(len(out) == count and len(set(flat)) == 4 * count, "orbits")
                    for g in out:
                        for j in range(b):
                            ones = sum((x >> j) & 1 for x in g)
                            require(ones in (0, 2, 4), "unbalanced tag", j)
                else:
                    out = tuple((x,) for x in group[:count])
                    flat = tuple(g[0] for g in out)
                require(all(parity(x) for x in flat), "odd tags")
                return b, out
        b += 1


def owners(b, tags):
    index = {}
    for a, group in enumerate(tags):
        for tag in group:
            for j in (0, *(1 << t for t in range(b))):
                require(tag ^ j not in index, "tag overlap")
                index[tag ^ j] = a
    return index


def aligned(words, tagpos, b, tags, move):
    """Align from the zero setting by designated changes on tag neighborhoods."""
    which = owners(b, tags)
    return [w ^ (move[which[w >> tagpos]] if w >> tagpos in which else 0) for w in words]


@cache
def cube(m):
    """Full mask of the positions whose jth answer is zero."""
    top = 1 << m
    full = (1 << top) - 1
    return tuple(full // ((1 << (1 << j)) + 1) for j in range(m))


def flip(mask, zeros, step):
    return ((mask & zeros) << step) | ((mask >> step) & zeros)


def named_batch(m, before, after, j):
    """Find a differing named subset or prove none, allowing one changed column."""
    require(len(set(before)) == len(set(after)) == len(before) == len(after), "names")
    require(all(x ^ y in (0, 1 << j) for x, y in zip(before, after, strict=True)), "index")
    old, new = flags(before), flags(after)
    moved = flags(x for x, y in zip(before, after, strict=True) if x != y)
    zeros = cube(m)
    others = [i for i in range(m) if i != j]

    def recurse(index, keep, support1, many1, support2, many2):
        # Every included answer is represented by its full cube of completions.
        # Folding a missing position joins two such cells. The result has
        # multiplicity >=2 if either was multiple or if both were occupied.
        left = old & ~many1
        right = new & ~many2
        expected = left ^ (left & moved) ^ flip(left & moved, zeros[j], 1 << j)
        if expected != right:
            return keep

        if not left:
            return None
        for pos in range(index, len(others)):
            i = others[pos]
            delta = 1 << i
            z = zeros[i]
            cross1 = flip(support1, z, delta)
            cross2 = flip(support2, z, delta)
            out = recurse(
                pos + 1,
                keep ^ delta,
                support1 | cross1,
                many1 | flip(many1, z, delta) | (support1 & cross1),
                support2 | cross2,
                many2 | flip(many2, z, delta) | (support2 & cross2),
            )
            if out is not None:
                return out
        return None

    # Omitting j leaves the same individual word on every name.
    return recurse(0, (1 << m) - 1, old, 0, new, 0)


def control():
    """Cross-check the fold against direct name comparison and a negative case."""
    cases = 0
    bad = 0
    m = 3
    for label in range(1, 3 ** (1 << m)):
        assigned = [(label // (3**i)) % 3 for i in range(1 << m)]
        x = [i for i, a in enumerate(assigned) if a]
        y = [i ^ int(assigned[i] == 2) for i in x]
        if len(set(y)) < len(y):
            continue

        def check(w, subset):
            count = Counter(a & subset for a in w)
            return tuple(count[a & subset] == 1 for a in w)

        mismatches = {s for s in range(1 << m) if check(x, s) != check(y, s)}
        reported = named_batch(m, x, y, 0)
        require((not mismatches and reported is None) or reported in mismatches, "fold")
        cases += 1
        bad += int(bool(mismatches))
    require(named_batch(3, [0, 1, 2], [1, 0, 2], 0) is not None, "control")
    return {"compared": cases, "differing": bad}


def lines(n, k):
    """Construct the context array and verify every allowed projection."""
    require(k >= 3, "need three blocks")
    if n == 1:
        data = {1 << j for j in range(k)}
    else:
        pos = tuple(1 << (n * j) for j in range(k))
        low = (1 << n) - 1
        data = {v for v in range(1 << (n * k)) if all(not parity((v // x) & low) for x in pos)}
        require(len(data) == 1 << ((n - 1) * k), "base")
        for j, x in enumerate(pos):
            y = 3 * pos[(j + 1) % k]
            for w in range(1 << n):
                if not parity(w):
                    source = x * w + y
                    require(source in data and (source ^ x) not in data, "lines")
                    data.remove(source)
                    data.add(source ^ x)
    for chosen in powerset(range(n * k), n):
        mask = flags(chosen)
        block = (1 << n) - 1
        grid = Counter(v & mask for v in data)
        require(len(grid) == 1 << len(chosen), "missing cell")
        if any(mask == block << (n * j) for j in range(k)):
            require(
                all((count == 1) == bool(parity(cell)) for cell, count in grid.items()), "parity"
            )
        else:
            require(len(set(grid.values())) == 1 and min(grid.values()) >= 2, "marginal")
    return data


def background(p, t, depth, b):
    """All sparse option sets, all contexts and even tags."""
    opts = tuple(flags(s) for s in powerset(range(p), t - 1))
    return [
        x | (y << p) | (tag << (p + depth))
        for tag in range(1 << b)
        if not parity(tag)
        for y in range(1 << depth)
        for x in opts
    ]


def run(h, r, p, k):
    n, t = r + 1, h - r - 1
    pool = masks(p, t)
    b, tags = labels(h, len(pool))
    top = p + n * k
    m = top + b
    context = lines(n, k)
    fields = tuple(a | (((1 << n) - 1) << (p + n * j)) for a in pool for j in range(k))
    base = background(p, t, n * k, b)
    for a, (tag,) in zip(pool, tags, strict=True):
        for sub in powerset(list(positions(a)), t):
            x = flags(sub)
            common = parity(x) == parity(a)
            base.extend(
                x | (y << p) | (tag << top) for y in range(1 << (n * k)) if common == (y in context)
            )

    def inspect(words):
        return grids(words, m, h, r)

    d0, z0, w0, _, roots = inspect(base)
    require(set(w0) == set(fields) and max(roots)[0] == 1 << r, "fixed base")
    for f, field in enumerate(fields):
        i, j = divmod(f, k)
        column = p + n * j
        move = [0] * len(pool)
        move[i] = 1 << column
        curr = aligned(base, top, b, tags, move)
        require(named_batch(m, base, curr, column) is None, "name", field)
        counts, full, winners, _, opens = inspect(curr)
        require(counts == d0 and winners == w0, "public")
        require({x for x in z0 if z0[x] != full[x]} == {field}, "affected")
        require(sorted(z0[field]) == sorted(full[field]), "profile")
        require(max(opens)[0] == 1 << n, "changed optimum")
    return {
        "h": h,
        "r": r,
        "options": p,
        "blocks": k,
        "width": m,
        "tags": b,
        "names": len(base),
        "local_bits": len(fields),
        "all_batches": 1 << m,
        "affordable_full": len(z0),
        "scores": [1 << r, 1 << n],
        "contexts": len(context),
    }


def checked(path, data, check):
    encoded = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if check:
        require(Path(path).with_suffix(".json").read_text(encoding="utf-8") == encoded, "receipt")
        print("Verified", Path(path).name, "on", len(data["examples"]), "families.")
    else:
        print(encoded, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    cases = ((3, 0, 3, 3), (3, 1, 2, 3), (4, 0, 4, 3), (4, 1, 3, 3))
    args = parser.parse_args()
    out = {
        "control": control(),
        "extras": [len(lines(n, 3)) for n in (3, 4, 5)],
        "examples": [run(*case) for case in cases],
    }
    checked(__file__, out, args.check)


if __name__ == "__main__":
    main()
