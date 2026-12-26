"""Independent exact arrangement values from ordinary words and two binary versions.

A row (word, x, y, z) is one specimen. The installed versions are (x, y)
on A and (x, z) on B. Names have equal prior weight in both arrangements.
"""

from fractions import Fraction
from functools import cache
from math import comb


def adaptive(rows, width, horizon, *, frozen=False):
    """Return certificate, best guess at optimal certificate and unconstrained guess.

    The prior on the two arrangements is uniform. Each ordinary query
    reveals one bit of word. A fresh e query draws a new version on the
    original specimen. In the frozen control only its first answer matters.
    """
    full = (1 << len(rows)) - 1
    columns = tuple(sum(((w >> j) & 1) << i for i, (w, _, _, _) in enumerate(rows))
                    for j in range(width))
    # Bucket names by the number of versions giving one, separately for A and B.
    buckets = [[0, 0, 0], [0, 0, 0]]
    for i, (_, x, y, z) in enumerate(rows):
        buckets[0][x+y] |= 1 << i
        buckets[1][x+z] |= 1 << i

    @cache
    def splits(live):
        # Any previously bought ordinary column is now constant.
        return tuple((lo, live ^ lo) for col in columns if 0 < (lo := live & col) < live)

    @cache
    def counts(live):
        return tuple(tuple((live & group).bit_count() for group in groups)
                     for groups in buckets)

    @cache
    def solve(live, run, left):
        # run = 0, +t, -t or None means no e, t ones, t zeros, or both.
        # Likelihood units are 2^-t per specimen. After both outcomes,
        # every surviving name has weight one in those units for any t.
        if run == 0:
            a = b = live.bit_count()
        else:
            ca, cb = counts(live)
            a, b = ca[1], cb[1]
            if run is not None:
                bucket = 2 if run > 0 else 0
                a += ca[bucket] << abs(run)
                b += cb[bucket] << abs(run)
        # Pad every continuation to 'left' fair coins. An ordinary
        # action discards a coin. A reset branches on a new coin.
        if a*b == 0:
            return ((a+b) << left,)*3
        guess = max(a, b) << left
        best = (0, guess)
        if left:
            # The first two entries are optimized lexicographically. The
            # third component can select a completely different policy.
            for yes, no in splits(live):
                p, g, u = solve(yes, run, left-1)
                q, h, v = solve(no, run, left-1)
                best = max(best, (2*(p+q), 2*(g+h)))
                guess = max(guess, 2*(u+v))
            if run is not None and (not frozen or run == 0):
                p, g, u = solve(live, run+1 if run >= 0 else None, left-1)
                q, h, v = solve(live, run-1 if run <= 0 else None, left-1)
                best = max(best, (p+q, g+h))
                guess = max(guess, u+v)
        return (*best, guess)

    result = [tuple(Fraction(z, 2*len(rows) << h) for z in solve(full, 0, h))
              for h in range(horizon+1)]
    solve.cache_clear()
    return result


def batches(rows, width, horizon, *, frozen=False):
    """Enumerate ordinary subsets and e multiplicities with binomial likelihoods."""
    by_cost = [set() for _ in range(horizon+1)]
    # Count the version strings realizing ONE particular length-t answer
    # with j ones. There are comb(t,j) such answers, each of equal mass.
    multiplicities = [tuple((comb(t, j), tuple(r**j * (2-r)**(t-j) for r in range(3)))
                            for j in range(t+1)) for t in range(horizon+1)]
    for selection in range(1 << width):
        cost = selection.bit_count()
        if cost > horizon:
            continue
        blocks = {}
        for word, x, y, z in rows:
            cell = blocks.setdefault(word & selection, [0]*6)
            cell[x+y] += 1
            cell[3+x+z] += 1
        limit = min(1, horizon-cost) if frozen else horizon-cost
        for t in range(limit+1):
            prove = guess = 0
            for copies, (u, v, w) in multiplicities[t]:
                for i, j, l, r, s, q in blocks.values():
                    a = i*u + j*v + l*w
                    b = r*u + s*v + q*w
                    if a == 0 or b == 0:
                        prove += (a+b)*copies
                    guess += max(a, b)*copies
            by_cost[cost+t].add((prove << (horizon-t), guess << (horizon-t)))
    frontiers = []
    den = 2*len(rows) << horizon
    attained = set()
    for points in by_cost:
        attained.update(points)
        frontier = []
        for p, g in sorted(attained, reverse=True):
            if not frontier or g > frontier[-1][1]:
                frontier.append((p, g))
        frontiers.append([(Fraction(p, den), Fraction(g, den)) for p, g in frontier])
    return frontiers
