"""Serial and interleaved schedules, including exact deadline probabilities.

A serial strategy adapts across devices but completes one before starting
another. The interleaving calculation for B postpones the only branch with
a genuine choice of residual time laws. It is optimal among policies whose
continuations always minimize mean completion time.
"""

from fractions import Fraction
from itertools import accumulate
from math import comb

from .finite import mean_family, require


def pareto(histograms):
    """Any continuation can only improve when given extra time."""
    cdfs = {h: tuple(accumulate(h)) for h in histograms}
    return tuple(
        x
        for x in histograms
        if not any(
            y != x and all(a >= b for a, b in zip(cdfs[y], cdfs[x], strict=True))
            for y in histograms
        )
    )


def serial(histograms, n):
    """Yield success counts for all deadlines, one device count at a time."""
    laws = pareto(histograms)
    width = len(laws[0]) - 1
    size = sum(laws[0])
    first = min(next(i for i, c in enumerate(h) if c) for h in laws)
    last = min(max(i for i, c in enumerate(h) if c) for h in laws)
    require(all(sum(h) == size and len(h) == width + 1 for h in laws), "inconsistent depth laws")
    sparse = tuple(tuple((i, c) for i, c in enumerate(h) if c) for h in laws)
    curr = [1]
    yield curr
    mass = 1
    for k in range(1, n + 1):
        old = curr + [mass] * width + [0] * width
        mass *= size
        curr = [0] * (k * first)
        # Negative subscripts always address the trailing impossible region.
        for b in range(k * first, k * last):
            curr.append(max(sum(c * old[b - i] for i, c in h) for h in sparse))
        curr.append(mass)
        yield curr


def fixed_costs(n):
    """Coefficients of (4 + 7 x + 2 x^2)^n. Add three steps per fixed child."""
    c = [4**n]
    for j in range(1, 2 * n + 1):
        val = (n + 1 - j) * 7 * c[-1]
        if j >= 2:
            val += (2 * n + 2 - j) * 2 * c[-2]
        x, r = divmod(val, 4 * j)
        require(not r and x >= 0, "polynomial power identity")
        c.append(x)
    require(sum(c) == 13**n, "fixed branch mass")
    return c


def at(scores, b):
    return 0 if b < 0 else scores[min(len(scores) - 1, b)]


def delayed(n, budget):
    """Exact success count out of 24**n. Here budget includes every opening."""
    low = (0, 0, 1, 2, 8, 0)
    high = (0, 0, 0, 6, 3, 2)
    total = 0
    for k, choices in enumerate(serial((low, high), n)):
        # First use test 5 everywhere. The k zeros still need their 11-row subtrees.
        slack = budget - n - 3 * (n - k)
        ways = sum(freq * at(choices, slack - j) for j, freq in enumerate(fixed_costs(n - k)))
        total += comb(n, k) * ways
    return total


def audit(data, stop=128):
    require(stop >= 2 and stop.bit_count() == 1, "use a power-of-two stopping point")
    hs = data["b"]["histograms"]
    optimal = mean_family(hs)
    serial_all = serial(hs, stop)
    serial_mean = serial(optimal, stop)
    observations = []
    for n, (x, y) in enumerate(zip(serial_all, serial_mean, strict=True)):
        if not n or (n > 8 and n.bit_count() != 1):
            continue
        b = (19 * n) // 4
        i, j, k = at(x, b), at(y, b), delayed(n, b)
        m = 24**n
        require(0 <= j <= i <= m and j <= k <= m, "inclusion of feasible strategies")
        if n <= 2:
            best = data["b"]["two_devices"][b] if n == 2 else max(data["b"]["forced"][b - 1])
            require(max(i, k) <= best, "unconstrained planner")
        observations.append(
            dict(
                copies=n,
                budget=b,
                rows=m,
                serial=i,
                serial_mean=j,
                interleaved_mean=k,
                serial_rate=float(Fraction(i, m)),
                serial_mean_rate=float(Fraction(j, m)),
                interleaved_mean_rate=float(Fraction(k, m)),
            )
        )
    return observations
