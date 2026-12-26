"""Exact integer checks. No simulator, training code, or policy optimizer imports."""

from collections import Counter
from functools import cache


def require(ok, *detail):
    if not ok:
        raise ValueError(detail)


def rows(cols, n):
    return [tuple(x >> i & 1 for x in cols) for i in range(n)]


def validate(n, cols, paired):
    ordinary = cols[:-4] if paired else cols[:-3]
    x, *changes, control = cols[len(ordinary):]
    base = rows(ordinary, n)
    cells = {sum(1 << i for i, v in enumerate(base) if v == key) for key in set(base)}

    def classes(t):
        return {z for p in cells for z in (p & t, p & ~t) if z}

    sizes = [next(v.bit_count() for v in classes(x) if v >> i & 1) for i in range(n)]

    def report(t):
        return Counter((j, b, sizes[i], t >> i & 1)
                       for i, name in enumerate(base) for j, b in enumerate(name))

    require(classes(x) != cells == classes(control), "control")
    for t in (x, *changes, control):
        cuts = {min(c, ((1 << n)-1) ^ c) for c in (*ordinary, t)}
        require(t.bit_count() == x.bit_count() and 0 not in cuts and
                len(cuts) == len(ordinary)+1, "degenerate or mismatched cut")
    for t in changes:
        require(4 <= (x ^ t).bit_count() <= n-4, "distance")
        require(classes(t) == classes(x) and report(t) == report(x), "margins")
        require(any((p & x).bit_count() != (p & t).bit_count() for p in cells), "exchange")
    if paired:
        y, z = changes
        for c in (y, z):
            p = (y ^ z) & (c ^ x)
            require(p in cells and p.bit_count() == 2 and (p & x).bit_count() == 1, "swap")
        require(sorted(rows((*ordinary, y), n)) == sorted(rows((*ordinary, z), n)),
                "changed observation law")
    return len(classes(x))


def calculate(n, cols, budget, *, paired=False, census=False):
    """Compute complete-tree multiplicities or optimize with early stopping allowed."""
    ordinary = cols[:-4] if paired else cols[:-3]
    x, y = cols[len(ordinary):len(ordinary)+2]
    z = cols[-2] if paired else y
    full = (1 << n)-1
    masks = tuple((c, c, c) for c in ordinary) + ((x, y, z),)
    actions = tuple(range(len(masks)))

    def split(cell, j):
        right = tuple(a & b for a, b in zip(cell, masks[j], strict=True))
        return tuple(a ^ b for a, b in zip(cell, right, strict=True)), right

    def grade(cell):
        left, r, s = cell
        mass = left.bit_count()+r.bit_count()
        a = mass if (left | r).bit_count() == 1 else 0
        if paired:
            require(r.bit_count() == s.bit_count(), "mass mismatch")
            b = mass if (left | s).bit_count() == 1 else 0
            require(a == b or sorted((a, b)) == [0, 2], "leaf law")
        else:
            b = int(left.bit_count() == 1) + int(r.bit_count() == 1)
        return a, b

    root = (full, full, full)
    if census:
        @cache
        def complete(cell, unused, depth):
            if not depth:
                return Counter({grade(cell): 1})
            result = Counter()
            for j in unused:
                left, right = split(cell, j)
                rem = tuple(i for i in unused if i != j)
                for (a, b), v in complete(left, rem, depth-1).items():
                    for (c, d), w in complete(right, rem, depth-1).items():
                        result[a+c, b+d] += v*w
            return result

        histogram = complete(root, actions, budget)
        complete.cache_clear()
        return histogram

    # Independent lexicographic objectives, breaking residual ties by minimum cost.
    def stop(a, b):
        return (a, 0, 0), (b, a, 0), (b, -a, 0), (a+b, 0, 0)

    @cache
    def solve(cell, depth):
        result = stop(*grade(cell))
        if depth:
            for j in actions:
                children = split(cell, j)
                if cell not in children:
                    choice = buy(cell, children, depth)
                    result = tuple(map(max, result, choice))
        return result

    def buy(cell, children, depth):
        mass = cell[0].bit_count()+cell[1].bit_count()
        left, right = [solve(child, depth-1) for child in children]
        return tuple((a+d, b+e, c+f-mass)
                     for (a, b, c), (d, e, f) in zip(left, right, strict=True))

    opts = [buy(root, split(root, j), budget) for j in actions]
    (a, _, ac), (b, hi, bc), (_, lo, _), (shared, _, _) = solve(root, budget)
    solve.cache_clear()
    first = [q[0][0] for q in opts]
    second = [q[1][0] for q in opts]
    require(a == max(first) and b == max(second), "opening mismatch")
    if paired:
        loss = a+b-max(map(sum, zip(first, second, strict=True)))
        profile = [abs(a-b), loss, a+b-shared]
        return dict(openings=[first, second], common=shared, profile=profile)
    return dict(openings=[first, second], public=[a, -ac], assisted=[b, -bc],
                transferred=[-lo, hi])
