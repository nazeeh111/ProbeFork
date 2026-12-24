"""Derive signed singleton candidates by comparing subsets of the ordinary cube."""

from collections import defaultdict
from functools import cache
from itertools import combinations, permutations, product

WORDS = range(32)
BITS = [tuple(x >> j & 1 for j in range(5)) for x in WORDS]
PAIR_CELLS = [
    [frozenset(x for x in WORDS if x & m == r) for r in WORDS if r & ~m == 0]
    for m in WORDS
    if m.bit_count() == 2
]


def changes():
    """Disjoint sets of changed e=0 and e=1 sites with matching marginals."""
    sites = [x for x in WORDS if x.bit_count() >= 3]
    buckets = defaultdict(list)
    for size in range(1, len(sites) // 2 + 1):
        for positions in combinations(sites, size):
            columns = zip(*(BITS[x] for x in positions), strict=True)
            key = (size, *map(sum, columns))
            buckets[key].append(frozenset(positions))
    return {
        (a, b)
        for choices in buckets.values()
        for a, b in permutations(choices, 2)
        if a.isdisjoint(b)
    }


def representatives(ordered):
    """Take one orbit representative under ordinary permutations and arm exchange."""
    permuted = [
        [sum(BITS[x][i] << j for j, i in enumerate(p)) for x in WORDS]
        for p in permutations(range(5))
    ]
    remaining = ordered.copy()
    while remaining:
        a, b = min(remaining, key=lambda pair: tuple(sorted(s) for s in pair))
        orbit = set()
        for p in permuted:
            x, y = (frozenset(p[i] for i in side) for side in (a, b))
            orbit.update(((x, y), (y, x)))
        if not orbit <= remaining:
            raise ValueError("changed orbits overlap or include an infeasible assignment")
        remaining -= orbit
        yield a, b


@cache
def feasible(counts):
    """Can this one projection possibly match, ignoring all other constraints?"""
    ranges = [range(9 - a - b) for a, b, _, _ in counts]
    for doubles in product(*ranges):
        left = []
        right = []
        for (a, b, c, d), n in zip(counts, doubles, strict=True):
            left.extend((a + n, b + n))
            right.extend((c + n, d + n))
        if sorted(left) == sorted(right):
            return True
    return False


def candidates():
    """Anchor an unchanged positive site at zero and test each two-bit profile."""
    ordered = changes()
    reps = list(representatives(ordered))
    tested = 0
    patterns = []
    for a, b in reps:
        available = [x for x in range(1, 32) if all((x ^ y).bit_count() >= 3 for y in a | b)]
        for states in product(".bB", repeat=len(available)):
            tested += 1
            other = dict(zip(available, states, strict=True))
            c = frozenset(x for x in other if other[x] == "b")
            d = frozenset(x for x in other if other[x] == "B") | {0}
            arms = (a | c, b | d, b | c, a | d)
            for cells in PAIR_CELLS:
                # The order of the four cells does not affect this local question.
                counts = tuple(sorted(tuple(len(s & cell) for s in arms) for cell in cells))
                if not feasible(counts):
                    break
            else:
                pattern = ["."] * 32
                for symbol, positions in zip("aAbB", (a, b, c, d), strict=True):
                    for x in positions:
                        pattern[x] = symbol
                patterns.append("".join(pattern))
    return (len(ordered), len(reps), tested), sorted(patterns)


if __name__ == "__main__":
    print(*candidates()[1], sep="\n")
