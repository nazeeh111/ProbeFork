"""Check the sharp price separation for a single changed test at any matched order."""

from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product

from .direct import Table, require, terminal, weights


def family(k, d):
    """Coordinates in increasing bit order are c, e, x, y, r."""
    if type(k) is not int or k < 1 or type(d) is not int or d < 3:
        raise ValueError("require positive order and at least three data bits")
    n = 1 << d
    u = n - 1
    arms = ([], [])
    for c, p, r in product(range(1 << (k - 1)), (0, 1), range(n)):
        e = p ^ (c.bit_count() & 1)
        if p == 0:
            x = (r == 0)
            y = r in (0, 1, u ^ 1, 2, u ^ 2)
        else:
            x = r in (0, 1, u ^ 1, u)
            y = r in (0, u)
        common = c | (x << k) | (y << (k + 1)) | (r << (k + 2))
        for arm in (0, 1):
            output = e ^ (arm and r == u)
            arms[arm].append(common | (output << (k - 1)))
    return Table(f"sharp{k}d{d}", k, k + d + 2, tuple(map(tuple, arms)))


def inspect(table):
    """Enumerate labeled projections and every subset that isolates any name."""
    k, m, n = table.order, table.width, table.size
    e = 1 << (k - 1)
    x = 1 << k
    y = 1 << (k + 1)
    shares = x - 1
    changes = Counter(a ^ b for a, b in zip(*table.arms, strict=True))
    require(changes == Counter({0: n - x, e: x}), changes)
    for arm in table.arms:
        require(len(set(arm)) == n, "repeated full words")
        minority = [min(Counter(bool(w & (1 << j)) for w in arm).values())
                    for j in range(m)]
        require(minority.count(minority[k]) == 1, minority)
    successful = [[], []]
    populations = {}
    for mask in range(1 << m):
        if mask.bit_count() > k + 1:
            continue
        rows = tuple(Counter(w & mask for w in arm) for arm in table.arms)
        populations[mask] = rows
        if mask.bit_count() <= k:
            require(rows[0] == rows[1], "premature difference")
        for i, counts in enumerate(rows):
            if 1 in counts.values():
                successful[i].append(mask)
    require(successful == [[shares | x], [shares | y]], successful)
    return populations


def solve(table, populations, strength, channel):
    """Try all prefix actions, including stops, and every last choice per symbol."""
    tests = [1 << j for j in range(table.width)]
    laws = weights(channel, strength)
    denominator = 2 * strength.denominator

    @cache
    def visit(mask, bits):
        n = populations[mask][0][bits]
        if not n:
            return 0, 0
        available = [test for test in tests if not test & mask]
        if mask.bit_count() == table.order:
            menu = tuple(
                tuple((a[bits] == 1) + (a[bits | t] == 1) for a in populations[mask | t])
                for t in available
            )
            count, _, cost, _ = terminal(n, menu, laws, denominator, 0)
            return count, cost
        best = (int(n == 1) * 2 * denominator, 0)
        for t in available:
            a, b = visit(mask | t, bits), visit(mask | t, bits | t)
            best = max(best, (a[0] + b[0], a[1] + b[1] - 2*n*denominator))
        return best

    count, cost = visit(0, 0)
    return Q(count, denominator), Q(-cost, denominator)


def check(k, d, compare=False):
    table = family(k, d)
    populations = inspect(table)
    settings = (Q(0), Q(1, 7), Q(1, 2), Q(999, 1000), Q(1))
    results = {}
    for q, channel in product(settings, ("flip", "erase")):
        delta = q if channel == "erase" or q == 1 else 0
        expected = (1 << k, table.size * (2*(k + 1) - delta))
        result = solve(table, populations, q, channel)
        require(result == expected, (table.name, q, channel, result, expected))
        results[q, channel] = result
    if compare:
        from probefork import Signal, SignalOracle, Table as Model
        models = [
            Model(table.size, tuple(sum(((word >> j) & 1) << i for i, word in enumerate(arm))
                                    for j in range(table.width)))
            for arm in table.arms
        ]
        oracle = SignalOracle(*models, k + 1)
        curve = oracle.curve()
        require(len(curve) == 1 and (curve[0].raw, curve[0].gain) == (1 << k, 0), curve)
        for (q, channel), expected in results.items():
            actual = oracle.value(Signal(q, channel))
            require((actual.solved, actual.purchases) == expected, (actual, expected))
    return {
        "size": table.size,
        "subsets": len(populations),
        "values": len(results),
        "successes": int(results[Q(1, 2), "flip"][0]),
        "flip_cost_at_half": int(results[Q(1, 2), "flip"][1]),
        "erase_cost_at_half": int(results[Q(1, 2), "erase"][1]),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="check the package as well")
    args = parser.parse_args()
    for k, d in ((1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (2, 5)):
        print(k, d, check(k, d, args.compare), flush=True)
