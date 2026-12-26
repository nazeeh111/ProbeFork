"""Integer enclosures for the represented smooth leaf and exact action maximizers."""

from fractions import Fraction
from functools import cache
from typing import NamedTuple

SCALE = 10**30
UNIT = SCALE // 10**6
FULL = 2**32 - 1
STOP = -1


def require(condition, *details):
    if not condition:
        raise ValueError(details)


class Score(NamedTuple):
    low: int
    high: int
    # The canonical multiset of original (worlds, names) pairs at nonempty leaves.
    cells: tuple[tuple[int, int], ...]


def ceil(x, y):
    return -(-x // y)


def nearest(x):
    """Divide by UNIT and round to nearest integer with half cases to even."""
    whole, rem = divmod(x, UNIT)
    return whole + (2 * rem > UNIT or (2 * rem == UNIT and whole % 2 == 1))


@cache
def leaf(coeff, d, mass, names):
    """Return lower and upper bounds on SCALE times the smooth total."""
    a, b, c = coeff
    k = d * mass
    t = 8 * (a + 2 * b * (k - names) + c * k) / k
    p, q = abs(t).as_integer_ratio()
    require(p < 98 * q, "exponential outside tail bound")
    # Enclose exp(|t|) using 96 terms beyond the constant and a geometric tail.
    low = high = small = large = SCALE
    for j in range(1, 97):
        small = small * p // (j * q)
        large = ceil(large * p, j * q)
        low += small
        high += large
    high += ceil(large * p * 98, 97 * (98 * q - p))
    lo = 3 * k * SCALE * (low - SCALE) // (low + SCALE)
    hi = ceil(3 * k * SCALE * (high - SCALE), high + SCALE)
    require(0 <= hi - lo < 10**10, "loose arithmetic enclosure")
    if t < 0:
        lo, hi = -hi, -lo
    return Score(lo, hi, ((mass, names),))


class Bound(NamedTuple):
    score: Score
    # Pruned trees are counted once per choice of split on an occupied node.
    trees: int
    min_wins: int
    max_wins: int
    min_cost: int
    max_cost: int


def decide(options):
    """Bound every action. Equality of leaf multisets proves exact ties."""
    winner = max(options.values(), key=lambda v: v.score.low)
    exact = []
    rounded = {}
    for action, choice in options.items():
        v = choice.score
        if v.high >= winner.score.low:
            require(v.cells == winner.score.cells, "undecided exact comparison", v, winner)
            exact.append(action)
        a, b = nearest(v.low), nearest(v.high)
        require(a == b, "undecided rounding", v)
        rounded[action] = a
    value = max(rounded.values())
    ties = tuple(j for j in rounded if rounded[j] == value)
    require(set(exact).issubset(ties), "nonmonotone rounding")
    optima = [options[j] for j in exact]
    return (
        Bound(
            winner.score,
            sum(v.trees for v in optima),
            min(v.min_wins for v in optima),
            max(v.max_wins for v in optima),
            min(v.min_cost for v in optima),
            max(v.max_cost for v in optima),
        ),
        tuple(exact),
        ties,
    )


def merge(a, b, mass):
    total = Score(
        a.score.low + b.score.low,
        a.score.high + b.score.high,
        tuple(sorted(a.score.cells + b.score.cells)),
    )
    return Bound(
        total,
        a.trees * b.trees,
        a.min_wins + b.min_wins,
        a.max_wins + b.max_wins,
        mass + a.min_cost + b.min_cost,
        mass + a.max_cost + b.max_cost,
    )


def solve(weights, columns, d, stop):
    """Optimize over three binary purchases with informative splits only."""
    coeff = tuple(map(Fraction, weights))
    decisions = {}
    roots = {}
    public = {}
    rounded = {}
    exact_q = {}

    @cache
    def visit(mask, depth):
        mass = mask.bit_count()
        count = ((mask & 65535) | (mask >> 16)).bit_count()
        wins = mass if count == 1 else 0
        key = mask, depth
        public[key] = wins
        options, range_by_test = {}, {}
        if depth:
            for j, col in enumerate(columns):
                yes = mask & col
                if 0 < yes < mask:
                    l, r = (mask ^ yes, depth - 1), (yes, depth - 1)
                    options[j] = merge(visit(*l), visit(*r), mass)
                    range_by_test[j] = tuple(x + y for x, y in zip(rounded[l], rounded[r]))
                    value = public[l] + public[r]
                    public[key] = max(public[key], value)
                    if depth == 3:
                        exact_q[j] = value
        if stop or not options:
            score = leaf(coeff, d, mass, count)
            options[STOP] = Bound(score, 1, wins, wins, 0, 0)
            range_by_test[STOP] = wins, wins
        if depth == 3:
            roots.update(options)
        best, true, ties = decide(options)
        decisions[key] = true, ties
        rounded[key] = (
            min(range_by_test[j][0] for j in ties),
            max(range_by_test[j][1] for j in ties),
        )
        return best

    key = FULL, 3
    answer = visit(*key)
    visit.cache_clear()
    require(answer.min_wins == answer.max_wins <= public[key], "inconsistent score")
    require(sum(s for s, _ in answer.score.cells) == 32, "missing world")
    require(sum(s for s, n in answer.score.cells if n == 1) == answer.min_wins, "count mismatch")
    return answer, roots, exact_q, decisions, rounded[key]
