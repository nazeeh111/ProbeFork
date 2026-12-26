"""Check the compressed solvers by assigning every setting tape its own world."""

from fractions import Fraction
from functools import cache
from itertools import combinations

from .__main__ import require, specimens
from .solver import adaptive, batches


def conflict():
    """A frozen-law match where even adaptive objectives disagree at cost three."""
    for word in (0b0000, 0b0100):
        for x in (0, 1):
            yield word, x, x, 1-x
    for word in (0b1100, 0b1111):
        for x in (0, 1):
            yield word, x, 1-x, x
    for word in (0b0101, 0b0110, 0b1101, 0b1110):
        x = ((word >> 3) ^ (word >> 1)) & 1
        for _ in (0, 1):
            yield word, x, 1-x, 1-x


def expanded(rows, width, horizon, frozen):
    """No inferred response types. List each specimen, arrangement and tape."""
    worlds = [(word, tuple(row[1+side] if tape & (1 << (0 if frozen else j)) else row[0]
                           for j in range(horizon)))
              for side in (0, 1) for word, *row in rows for tape in range(1 << horizon)]
    den = len(worlds)
    root = (1 << den)-1
    first = (1 << (den//2))-1
    ordinary = tuple(sum(1 << i for i, (w, _) in enumerate(worlds) if w & (1 << j))
                     for j in range(width))
    resets = tuple(sum(1 << i for i, (_, z) in enumerate(worlds) if z[j])
                   for j in range(horizon))

    def leaf(live):
        n = live.bit_count()
        a = (live & first).bit_count()
        return n if a in (0, n) else 0, max(a, n-a)

    @cache
    def choose(live, tests, step, left):
        prove, guess = leaf(live)
        wants = {(prove, guess, guess)}
        if left:
            # Include even constant measurements, used columns excluded.
            for j in (*tests, width):
                cut = resets[step] if j == width else ordinary[j]
                args = tuple(t for t in tests if t != j), step+int(j == width), left-1
                yes, no = live & cut, live & ~cut
                p, g, u = choose(yes, *args)
                q, h, v = choose(no, *args)
                wants.add((p+q, g+h, u+v))
        return (*max(pair[:2] for pair in wants), max(pair[2] for pair in wants))

    dynamic = []
    points = set()
    frontier = []
    for h in range(horizon+1):
        dynamic.append(tuple(Fraction(v, den) for v in choose(root, tuple(range(width)), 0, h)))
        for n in range(min(h, width)+1):
            for subset in combinations(ordinary, n):
                cells = [root]
                for cut in subset + resets[:h-n]:
                    cells = [child for c in cells for child in (c & cut, c & ~cut) if child]
                p, g = zip(*(leaf(c) for c in cells), strict=True)
                points.add((Fraction(sum(p), den), Fraction(sum(g), den)))
        frontier.append({(p, g) for p, g in points if not any(
            q >= p and v >= g and (q, v) != (p, g) for q, v in points)})
    choose.cache_clear()
    return dynamic, frontier


def compare(rows, width, horizon):
    for frozen in (True, False):
        trees, plans = expanded(rows, width, horizon, frozen)
        require(adaptive(rows, width, horizon, frozen=frozen) == trees, "adaptive mismatch")
        require(list(map(set, batches(rows, width, horizon, frozen=frozen))) == plans,
                "fixed mismatch")
        if frozen:
            require(all(t == (0, Fraction(1, 2), Fraction(1, 2)) for t in trees), "frozen match")
    return trees, plans


def check():
    compare(list(specimens(2)), 5, 6)
    trees, plans = compare(list(conflict()), 4, 4)
    require(trees[3] == (Fraction(1, 32), Fraction(19, 32), Fraction(5, 8)), "conflict")
    require(plans[3] == {(Fraction(1, 32), Fraction(9, 16)), (0, Fraction(5, 8))}, "frontier")
    print("Expanded all tapes for order two through six purchases and the 16-name control")
    print("Control at three purchases", *map(str, trees[3]))


if __name__ == "__main__":
    check()
