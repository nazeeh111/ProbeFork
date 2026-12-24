"""Recompute the shared-deadline examples from the printed column masks.

The reference uses only the Python standard library. All finite optimizations
use integer counts. The --evidence option compares a saved audit after the
computations finish. Use the separate api_probe module to test ProbeFork.
"""

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from operator import add
from pathlib import Path

# The paper's displayed masks, with row zero in the least significant bit.
MASKS = {
    "pooled": (24, (15945702, 16547064, 12611712, 8421120, 16744448), (7006805, 10131125)),
    "pooled-perfect": (16, (64510, 33784, 58144, 64960, 65024), (45165, 21397)),
}


# Depth is the index. Each coefficient counts equally likely rows.
SHALLOW = (0, 0, 1, 2, 3, 2, 16)
A_FAST = (0, 0, 0, 0, 9, 13, 2)
B_HIGH = (0, 0, 0, 0, 10, 10, 4)
B_LOW = (0, 0, 0, 1, 6, 15, 2)


def check(condition, label):
    if not condition:
        raise ValueError(label)


def build_rows(design, side, d):
    """Expand d independent bits and mask the changed detector by their parity."""
    n, common, last = MASKS[design]
    masks = (*common, last[side])
    check(all(0 < m < 1 << n for m in masks), "mask overflow")
    seed = list(zip(*(format(c, f"0{n}b")[::-1] for c in masks), strict=True))
    rows = []
    for bits in product("01", repeat=d):
        for row in seed:
            parity = (int(row[-1]) + bits.count("1")) % 2
            rows.append(row[:-1] + bits + (str(parity),))
    return rows


def projections(rows, order):
    """Enumerate every conditional row set via fixed batches before planning."""
    cells, records, labeled = set(), [], {}
    for mask in range(2 ** len(rows[0])):
        selected = [j for j in range(len(rows[0])) if mask & (1 << j)]
        buckets = defaultdict(list)
        for i, row in enumerate(rows):
            buckets[tuple(row[j] for j in selected)].append(i)
        cells.update(frozenset(ids) for ids in buckets.values())
        profile = sorted(map(len, buckets.values()))
        named = sorted(ids[0] for ids in buckets.values() if len(ids) == 1)
        records.append([mask, profile, named])
        if len(selected) <= order:
            labeled[mask] = {word: len(ids) for word, ids in buckets.items()}
    return cells, records, labeled


def mean(h):
    return Fraction(sum(i * v for i, v in enumerate(h)), sum(h))


def variance(h):
    return Fraction(sum(i * i * v for i, v in enumerate(h)), sum(h)) - mean(h) ** 2


def best_vector(alternatives):
    """Charge one test and optimize the child counts for every deadline."""
    it = iter(alternatives)
    a, b = next(it)
    result = list(map(add, a, b))
    for a, b in it:
        result = list(map(max, result, map(add, a, b)))
    result.pop()
    result.insert(0, 0)
    return result


class Game:
    """Canonicalize states with identical sets of unordered child games.

    A resolved cell has one row in these examples. Inductively equal games
    have the same population and all possible child games. Duplicate splits
    or flipped outcomes cannot change the optimum for any continuation.
    Retain the original labels for forced moves and forks.
    """

    def __init__(self, rows, cells):
        self.rows = rows
        self.n, self.width = len(rows), len(rows[0])
        check(len(set(rows)) == self.n, "distinct signatures required")
        self.all = frozenset(range(self.n))
        columns = [
            frozenset(i for i, r in enumerate(rows) if r[j] == "1") for j in range(self.width)
        ]
        self.states, self.tests, shapes = {}, {}, {}
        self.moves, self.efficient, self.cost = [], [], []
        for cell in sorted(cells, key=lambda x: (len(x), sorted(x))):
            tests = {}
            options = set()
            for j, ones in enumerate(columns):
                if cell.isdisjoint(ones) or cell <= ones:
                    continue
                tests[j] = cell - ones, cell & ones
                options.add(self.pair(tests[j]))
            self.tests[cell] = tests
            shape = tuple(sorted(options))
            if shape not in shapes:
                shapes[shape] = len(shapes)
                self.moves.append(shape)
                costs = {p: len(cell) + sum(self.cost[c] for c in p) for p in shape}
                optimum = min(costs.values(), default=0)
                self.cost.append(optimum)
                self.efficient.append(tuple(p for p in shape if costs[p] == optimum))
            self.states[cell] = shapes[shape]
        self.root = self.states[self.all]

    def pair(self, children):
        return tuple(sorted(self.states[child] for child in children))

    def closure(self, root, efficient):
        """Return reachable games in evaluation order, children before parents."""
        moves = self.efficient if efficient else self.moves
        reachable = {root}
        for x in range(root, 0, -1):
            if x in reachable:
                for a, b in moves[x]:
                    reachable.update((a, b))
        return [(x, moves[x]) for x in sorted(reachable) if x]

    @staticmethod
    def step(closure, continuation):
        """Optimize the next device against any continuation value."""
        scores = {0: continuation}
        for x, options in closure:
            scores[x] = best_vector((scores[a], scores[b]) for a, b in options)
        return scores

    def serial(self, root, copies, max_budget, efficient=False):
        """Solve every split directly with future devices in view."""
        closure = self.closure(root, efficient)
        first, sure = {0: 0}, {0: 0}
        for x, choices in closure:
            first[x] = 1 + min(min(first[a], first[b]) for a, b in choices)
            sure[x] = 1 + min(max(sure[a], sure[b]) for a, b in choices)
        # Store just the interval from first possible success to certain success.
        # At stage k the terminal array starts at budget (k-1)*first[root].
        # Entries below it are zero. Above (k-1)*sure[root] every tuple succeeds.
        current = [1]
        yield [1] * (max_budget + 1)
        for k in range(1, copies + 1):
            lo = k * first[root]
            hi = min(k * sure[root], max_budget)
            if hi < lo:
                yield [0] * (max_budget + 1)
                continue
            width = hi - lo + first[root] + 1
            terminal = current + [current[-1]] * (width - len(current))
            current = self.step(closure, terminal)[root][first[root] :]
            yield [0] * lo + current + [current[-1]] * (max_budget - hi)

    def forced(self):
        scores = self.step(self.closure(self.root, False), [1] * self.width)
        options = [self.pair(self.tests[self.all][j]) for j in range(self.width)]
        return [
            [scores[left][b] + scores[right][b] for left, right in options]
            for b in range(self.width)
        ]

    def pooled(self, copies, efficient=False):
        """Allow switching after every response. Solve all deadlines at once."""
        moves = self.efficient if efficient else self.moves
        terminal = [1] * (self.width * copies + 1)

        @cache
        def solve(fleet):
            if not fleet:
                return terminal

            def alternatives():
                for x in set(fleet):
                    parts = list(fleet)
                    parts.remove(x)

                    def child(c, others=parts):
                        return solve(tuple(sorted(others + [c])) if c else tuple(others))

                    for a, b in moves[x]:
                        yield child(a), child(b)

            return best_vector(alternatives())

        scores = solve((self.root,) * copies)
        solve.cache_clear()
        return scores

    def moment(self, z):
        """Direct Bellman optimization on unnormalized discounted counts."""
        totals = [Fraction(1)]
        extremum = max if z < 1 else min
        for options in self.moves[1:]:
            totals.append(z * extremum(totals[a] + totals[b] for a, b in options))
        return totals[self.root] / self.n

    def laws(self, efficient):
        """Separate audit of complete informative trees, encoded in base n+1."""
        base = self.n + 1
        options = self.efficient if efficient else self.moves
        packed = [{1}]
        for moves in options[1:]:
            packed.append({base * (p + q) for a, b in moves for p in packed[a] for q in packed[b]})

        def decode(v):
            return tuple(v // base**i % base for i in range(self.width + 1))

        return [tuple(sorted(map(decode, values))) for values in packed]

    def forks(self, efficient_laws):
        """Locate all efficient histories whose remaining time law can vary."""
        pending, visited, forks = [self.all], set(), {}
        while pending:
            cell = pending.pop()
            if cell in visited:
                continue
            visited.add(cell)
            x = self.states[cell]
            actions = {}
            for test, kids in self.tests[cell].items():
                a, b = self.pair(kids)
                if (a, b) not in self.efficient[x]:
                    continue
                pending.extend(kids)
                actions[str(test)] = sorted(
                    {
                        (0,) + tuple(map(add, p[:-1], q[:-1]))
                        for p in efficient_laws[a]
                        for q in efficient_laws[b]
                    }
                )
            if len(efficient_laws[x]) > 1:
                forks[str(sum(1 << i for i in cell))] = actions
        return forks

    def audit(self):
        laws = self.laws(False)[self.root]
        efficient = self.laws(True)
        winners = efficient[self.root]
        for h in laws:
            check(sum(h) == self.n, "incomplete histogram")
            check(sum(c << (self.width - i) for i, c in enumerate(h)) == 1 << self.width, "Kraft")
        mu = Fraction(self.cost[self.root], self.n)
        check(winners == tuple(h for h in laws if mean(h) == mu), "mean-optimal histories")
        return {
            "words": [int("".join(reversed(row)), 2) for row in self.rows],
            "forced": self.forced(),
            "histograms": laws,
            "optimal": winners,
            "variable_nodes": self.forks(efficient),
            "mean": str(mu),
            "variances": sorted(str(variance(h)) for h in winners),
            "two_devices": self.pooled(2),
        }


def pair(design, d):
    stats, games = [], []
    for side in range(2):
        rows = build_rows(design, side, d)
        check(len({r[:-1] for r in rows}) < len(rows), "detector must refine the partition")
        cells, records, labeled = projections(rows, d + 2)
        stats.append((records, labeled))
        games.append(Game(rows, cells))
    check(stats[0] == stats[1], (design, d, "batch mismatch"))
    return games, stats[0][0]


def check_lift(design, d, seed, serial_seed):
    """Compare the actual enlarged games with the translated seed curves."""
    games, _ = pair(design, d)
    for game, arm in zip(games, ("a", "b"), strict=True):
        old = seed[arm]
        forced = [[0] * game.width for _ in range(d)]
        for h in old["forced"]:
            forced.append([v * 2**d for v in h[:-1] + [max(h)] * (d + 1)])
        check(game.forced() == forced, (design, arm, d, "forced openings"))
        check(Fraction(game.cost[game.root], game.n) == Fraction(old["mean"]) + d, "mean")
        expected = [0] * (2 * d) + [v * 4**d for v in old["two_devices"]]
        check(game.pooled(2) == expected, (design, arm, d, "pooled translation"))
        serial = list(game.serial(game.root, 2, 2 * game.width))[-1]
        check(serial == [0] * (2 * d) + [v * 4**d for v in serial_seed[arm]], "serial lift")


def check_envelope(data):
    """Certify the exact maximizing moments over the full open unit interval.

    For z = A(x)/B(x), clear B(x)^6 and compare integer coefficients.
    A coefficientwise inequality proves the original inequality for x >= 0.
    The two substitutions cover [0, 1/2) and [1/2, 1). At 1 all scores agree.
    """

    def transform(h, a, b):
        out = [0] * len(h)
        for j, coefficient in enumerate(h):
            term = [coefficient]
            for c, d in [a] * j + [b] * (len(h) - 1 - j):
                term = [c * x + d * y for x, y in zip([*term, 0], [0, *term], strict=True)]
            out = list(map(add, out, term))
        return out

    comparisons = 0
    for side, right, slope in (
        ("a", A_FAST, Fraction(143, 32)),
        ("b", B_HIGH, Fraction(71, 16)),
    ):
        hs = data[side]["histograms"]
        for top, a, b, tilted in (
            (SHALLOW, (0, 1), (1, 2), Fraction(61, 16)),
            (right, (1, 1), (2, 1), slope),
        ):
            check(top in hs, "envelope attainer")
            check(mean([c << (6 - j) for j, c in enumerate(top)]) == tilted, "one-sided slope")
            bound = transform(top, a, b)
            for h in hs:
                delta = [u - v for u, v in zip(bound, transform(h, a, b), strict=True)]
                check(min(delta) >= 0, (side, h, "moment envelope"))
                # Strict for x > 0 against every genuinely different histogram.
                check(any(delta) == (h != top), (side, h, "strict moment envelope"))
                comparisons += 1
    check(comparisons == 174, "number of polynomial comparisons")
    # 24*(M_A - M_B) on 1/2 < z < 1 factors as z^4*(1-z)*(2z-1).
    difference = tuple(a - b for a, b in zip(A_FAST, B_HIGH, strict=True))
    check(difference == (0, 0, 0, 0, -1, 3, -2), "strict comparison between arms")


def quadratic_cdf(a, b, c, n, k):
    """Exact cumulative mass through x^k in (a+b*x+c*x^2)^n for 0 <= k < n.

    Condition on the number r of quadratic factors. Decrementing r adds a
    linear factor and raises the binomial cutoff by two. Pascal's identity
    then requires only two additional boundary terms per update. Each stored
    binomial count includes the common factor choose(n,r) times c^r.
    """
    check(0 <= k < n and min(a, b, c) > 0, "quadratic CDF domain")

    def divide(v, d):
        q, rem = divmod(v, d)
        check(not rem, "binomial division")
        return q

    r = k // 2
    m, j = n - r, k - 2 * r
    edge = subtotal = math.comb(n, r) * c**r * a**m
    if j:
        edge = divide(edge * m * b, a)
        subtotal += edge
    total = subtotal
    while r:
        first = divide(edge * (m - j) * b, (j + 1) * a)
        second = divide(first * (m - j - 1) * b, (j + 2) * a)
        edge = divide((a * second + b * first) * r, (m + 1) * c)
        subtotal = divide(((a + b) * (subtotal + first) + a * second) * r, (m + 1) * c)
        total += subtotal
        m, j, r = m + 1, j + 2, r - 1
    return Fraction(total, (a + b + c) ** n)


def discounted_bounds(a, b):
    """Recover the seven rounded moment bounds from the two original weights."""

    def upper(moment, z, n, budget, scale):
        # Cross-multiply integers. Normalize away four purchases per device.
        ratio = moment / z**4
        excess = budget - 4 * n
        num = scale * ratio.numerator**n * z.denominator**excess
        den = ratio.denominator**n * z.numerator**excess
        result, rem = divmod(num, den)
        return result + bool(rem)

    za, zb = Fraction(21, 20), Fraction(19, 20)
    ma, mb = a.moment(za), b.moment(zb)
    check(ma == Fraction(322255017, 256000000), "left moment")
    check(mb == Fraction(301171831, 384000000), "right moment")
    rows = []
    scale = 10**12
    for n in (24, 240, 2400, 4800, 9600, 19200, 38400):
        budget = n * 227 // 48
        u = upper(ma, za, n, budget + 1, scale)
        v = upper(mb, zb, n, budget, scale)
        gap = scale - u - v
        if n == 9600:
            check(gap == 971697623222, "original 9,600-copy lower bound")
        rows.append(
            {
                "copies": n,
                "budget": budget,
                "scale": scale,
                "a_failure_upper": u,
                "b_success_upper": v,
                "gap_lower": max(gap, 0),  # Lower bound on absolute separation.
            }
        )
    return {
        "z_left": str(za),
        "z_right": str(zb),
        "moment_left": str(ma),
        "moment_right": str(mb),
        "deadlines": rows,
    }


def check_large_gap(a, b):
    """Certify the signed gap using exact attainable A mass and a universal B bound."""
    n, budget = 9600, 45400
    excess = budget - 4 * n
    check(a.laws(True)[a.root] == (A_FAST,), "A completion law")
    achieved = quadratic_cdf(*A_FAST[4:], n, excess)

    # Discounted completion scores tensorize across all schedules. The upper
    # bound is (M_B(z)/z^4)^n / z^excess, including interleaved strategies.
    z = Fraction(24, 25)
    ratio = b.moment(z) / z**4
    check(ratio == Fraction(7277, 7500), "B discount at 24/25")
    upper = ratio**n / z**excess
    scale = 10**12
    a_floor = math.floor(achieved * scale)
    b_ceil = math.ceil(upper * scale)
    check((a_floor, b_ceil) == (999588605379, 18031813573), "outward rounding")
    check(achieved * scale > a_floor and upper * scale < b_ceil, "strict bounds")
    gap = a_floor - b_ceil
    check(gap == 981556791806 and gap * 10**6 > 981556 * scale, "98.1556 point gap")
    return a_floor, b_ceil, gap


def conditional(game):
    no, yes = game.tests[game.all][5]
    zero, one = game.states[no], game.states[yes]
    laws = game.laws(True)
    low, high = sorted(laws[zero], key=variance)
    (fixed,) = laws[one]
    check((len(no), len(yes)) == (11, 13), "test-5 branch sizes")
    check(low == (0, 0, 1, 2, 8, 0, 0), "zero branch, low variance")
    check(high == (0, 0, 0, 6, 3, 2, 0), "zero branch, high variance")
    check(fixed == (0, 0, 0, 4, 7, 2, 0), "one branch")
    check(mean(low) == mean(high) == Fraction(40, 11), "residual means")
    return zero, one, low, high, fixed


def check_forks(game, recorded):
    """Check every reachable state with multiple efficient completion laws."""
    no, _ = game.tests[game.all][5]
    _, _, low, high, _ = conditional(game)
    full_mask = str((1 << game.n) - 1)
    zero_mask = str(sum(1 << i for i in no))
    expected = {
        full_mask: {"3": [B_HIGH], "4": [B_LOW], "5": [B_HIGH, B_LOW]},
        zero_mask: {"3": [high], "4": [low]},
    }
    check(recorded == expected, "efficient choices at root and eleven-row branch")


def small_policy(game):
    """A feasible finite certificate without any interleaving theorem."""
    zero, one, _, high, fixed = conditional(game)
    second = {x: list(game.serial(x, 1, 7))[-1] for x in (zero, one)}
    check(second[zero][2:5] == [2, 7, 11], "zero branch")
    check(second[one][2:5] == [2, 5, 11], "one branch")
    counts = []
    for earlier, later in product((zero, one), repeat=2):
        # Pay for both openings, finish a one-branch first whenever present,
        # then optimize the other device for the remaining deadline.
        if later == one:
            earlier, later = later, earlier
        first = fixed if earlier == one else high
        counts.append(sum(c * second[later][7 - j] for j, c in enumerate(first)))
    check(counts == [91, 97, 97, 83], "two-copy witness")
    exact_serial = list(game.serial(game.root, 2, 9))[-1][9]
    check(exact_serial == 360 < sum(counts) == 368 < game.pooled(2)[9] == 384, "strict gain")
    return counts


def delayed(game, stop, requested):
    """Pay all openings, finish fixed branches, then solve pending ones serially.

    Compute fixed duration laws by adding a device at a time. Solve every
    pending continuation through its own local tests. No polynomial
    differentiation or list of possible serial histograms is needed.
    """
    zero, _, _, _, fixed = conditional(game)
    durations = [[1]]
    for _ in range(stop):
        old = durations[-1]
        new = [0] * (len(old) + game.width)
        for j, c in enumerate(fixed):
            if c:
                for i, ways in enumerate(old):
                    new[i + j] += c * ways
        durations.append(new)
    totals = {q: 0 for q in requested}
    limit = max(b for _, b in totals)
    for k, pending in enumerate(game.serial(zero, stop, limit, efficient=True)):
        for n, b in totals:
            if n < k or b < n:
                continue
            ways = durations[n - k]
            subtotal = sum(c * pending[b - n - j] for j, c in enumerate(ways[: b - n + 1]))
            totals[n, b] += math.comb(n, k) * subtotal
    return totals


def schedules(game, stop):
    targets = {n: 19 * n // 4 for n in range(1, stop + 1) if n <= 8 or n.bit_count() == 1}
    full = {(n, b) for n in range(1, 5) for b in range(6 * n + 1)}
    pending = delayed(game, stop, full.union(targets.items()))
    for n in range(1, 5):
        direct = game.pooled(n, efficient=True)
        check(all(direct[b] == pending[n, b] for b in range(len(direct))), "priority theorem")

    def serial(efficient):
        scores = game.serial(game.root, stop, targets[stop], efficient=efficient)
        return {n: row[targets[n]] for n, row in enumerate(scores) if n in targets}

    free, mean_only = serial(False), serial(True)
    results = []
    for n, b in targets.items():
        denom = game.n**n
        x, y, z = free[n], mean_only[n], pending[n, b]
        check(0 <= y <= min(x, z) <= max(x, z) <= denom, "feasible bounds")
        if n == 2:
            check((x, y, z) == (360, 324, 334), "two-device restricted comparisons")
        if n in (8, 128, 256):
            check(x < z, "strict finite gain")
        if n == 128:
            rates = tuple(round(Fraction(t * 10**6, denom)) for t in (x, z))
            check(rates == (572853, 580645), "published 128-device comparison")
        results.append(
            {
                "copies": n,
                "budget": b,
                "rows": denom,
                "serial": x,
                "serial_mean": y,
                "interleaved_mean": z,
                "serial_rate": x / denom,
                "serial_mean_rate": y / denom,
                "interleaved_mean_rate": z / denom,
            }
        )
    return results


def critical(game):
    """Check variance decomposition and independently integrate the limiting normal law."""
    _, _, low, high, fixed = conditional(game)
    p = Fraction(sum(low), game.n)
    v = (1 - p) * variance(fixed) + p * (1 - p) * (mean(low) - mean(fixed)) ** 2
    a, b = p * variance(low), p * variance(high)
    check((a, b, v) == (Fraction(25, 132), Fraction(3, 11), Fraction(131, 528)), "variances")
    check((a + v, b + v) == (Fraction(7, 16), Fraction(25, 48)), "total variances")
    common, residual = str(v), [str(a), str(b)]
    a, b, v = float(a), float(b), float(v)

    def controlled(x, t):
        l, h = math.sqrt(a + t), math.sqrt(b + t)
        if x < 0:
            return h / (h + l) * math.erfc(-x / (h * math.sqrt(2)))
        return 1 - l / (h + l) * math.erfc(x / (l * math.sqrt(2)))

    def expected(s):
        def integrand(z):
            return (
                controlled(s - math.sqrt(v) * z, 0) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            )

        # Split at the change of curvature, away from which the integrand is smooth.
        mid = s / math.sqrt(v)
        parts = []
        for left, right in ((-12, mid), (mid, 12)):
            count = 8192
            step = (right - left) / count
            total = math.fsum(
                (1 if j == 0 or j == count else 2 if j % 2 == 0 else 4) * integrand(left + step * j)
                for j in range(count + 1)
            )
            parts.append(step * total / 3)
        return math.fsum(parts)

    for s in (-3, -2, -1, -0.5, 0.5, 1, 2, 3):
        check(expected(s) > controlled(s, v), (s, "critical-window gap"))
    serial, inter = controlled(0, v), expected(0)
    check(0.52178 < serial < 0.52179 and 0.53657 < inter < 0.53658, "critical limits")
    return {"common": common, "residual": residual, "serial": serial, "interleaved": inter}


def compute(stop, lifts):
    """Rebuild both seed pairs, their lifts and the main scheduling example."""
    evidence = {}
    for name in MASKS:
        games, records = pair(name, 0)
        a, b = games
        data = {"matching": records, "a": a.audit(), "b": b.audit()}
        serial_seed = {
            side: list(game.serial(game.root, 2, 12))[-1]
            for side, game in zip("ab", games, strict=True)
        }
        laws = tuple(len(data[side]["histograms"]) for side in "ab")
        means = tuple(data[side]["mean"] for side in "ab")
        for d in range(1, lifts + 1):
            check_lift(name, d, data, serial_seed)
        print(
            f"{name}  |  matched through order {lifts + 2}  |  "
            f"completion laws {laws[0]}/{laws[1]}  |  means {means[0]} and {means[1]}",
            flush=True,
        )
        evidence[name] = data
        if name == "pooled":
            check(laws == (44, 43) and means == ("113/24", "19/4"), "24-row laws")
            check(data["a"]["forced"] == data["b"]["forced"], "single-device equality")
            check(tuple(map(max, data["a"]["forced"])) == (0, 1, 5, 12, 22, 24), "deadlines")
            check([data[s]["two_devices"][9] for s in "ab"] == [390, 384], "two devices")
            check_forks(b, data["b"]["variable_nodes"])
            counts = small_policy(b)
            print(f"B at n=2, budget 9  |  serial 360, policy {counts} = 368, optimal 384 of 576")
            check_envelope(data)
            print("Verified 174 polynomial comparisons and the slopes at z=1/2.")
            lower, upper, gap = check_large_gap(a, b)
            print(
                f"n=9600, budget 45400  |  A > 0.{lower:012d}, B < 0.{upper:012d}, "
                f"A - B > 0.{gap:012d}",
                flush=True,
            )
            data["critical"] = critical(b)
            print(
                "Critical limits at s=0  |  "
                f"serial {data['critical']['serial']:.9f}  |  "
                f"interleaved {data['critical']['interleaved']:.9f}",
                flush=True,
            )
            evidence["deadline_bounds"] = discounted_bounds(a, b)
            evidence["finite_schedules"] = schedules(b, stop)
            for row in evidence["finite_schedules"]:
                if row["copies"] in (8, 128, stop):
                    print(
                        f"n={row['copies']}, budget {row['budget']}  |  "
                        f"serial {row['serial_rate']:.9f}  |  "
                        f"delayed {row['interleaved_mean_rate']:.9f}"
                    )
        else:
            check(laws == (38, 37) and means == ("4", "65/16"), "16-row laws")
            check(data["a"]["optimal"] == ((0, 0, 0, 0, 16, 0, 0),), "perfect A")
            z = Fraction(3, 4)
            check(b.moment(z) / z**4 == Fraction(95, 96), "perfect B discounted upper bound")
    return evidence


def compare(actual, archive, path="root"):
    """Require exact discrete evidence and tolerate only numerical quadrature error."""
    if type(actual) is float:
        check(type(archive) is float and abs(actual - archive) < 1e-13, path)
    elif isinstance(actual, dict):
        check(isinstance(archive, dict) and set(actual) == set(archive), path)
        for key, item in actual.items():
            compare(item, archive[key], f"{path}.{key}")
    elif isinstance(actual, (list, tuple)):
        check(isinstance(archive, list) and len(actual) == len(archive), path)
        for j, (x, y) in enumerate(zip(actual, archive, strict=True)):
            compare(x, y, f"{path}[{j}]")
    else:
        check(type(actual) is type(archive) and actual == archive, (path, actual, archive))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path, help="compare to a saved pooled audit JSON after recomputation"
    )
    parser.add_argument(
        "--max-copies",
        type=int,
        choices=(8, 16, 32, 64, 128, 256),
        default=256,
        help="largest fleet in the finite schedule comparison (default 256)",
    )
    parser.add_argument(
        "--lifts",
        type=int,
        choices=range(4),
        default=3,
        help="largest number of added parity bits checked directly (default 3)",
    )
    args = parser.parse_args()
    result = compute(args.max_copies, args.lifts)
    if args.evidence:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
        if args.max_copies < 256:
            evidence["finite_schedules"] = [
                row for row in evidence["finite_schedules"] if row["copies"] <= args.max_copies
            ]
        compare(result, evidence)
        print(f"Matched {args.evidence} through n={args.max_copies}.")
    print("Independent schedule checks passed.")


if __name__ == "__main__":
    main()
