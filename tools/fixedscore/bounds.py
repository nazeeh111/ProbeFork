"""Rational bounds for the analytic scores and independent all-tie enumeration."""

from fractions import Fraction as Q
from functools import cache

SCALE = 10**12
B = (Q(1), Q(7, 4))


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


@cache
def enclose(t):
    """Enclose tanh(t), scaling only at the end. All operations here are exact."""
    x = 2*abs(t)
    require(isinstance(t, Q) and x < 98, "invalid argument", t)
    term = low = Q(1)
    for degree in range(1, 97):
        term *= x/degree
        low += term
    high = low + (term*x/97)/(1-x/98)
    a = (SCALE*(low-1)/(low+1)) // 1
    b = -((-SCALE*(high-1)/(high+1)) // 1)
    return (a, b) if t >= 0 else (-b, -a)


def constants():
    thousand = SCALE//1000
    for t, lo in zip(map(Q, (1, 2, "5/2", 4, 5)),
                     (761, 964, 986, 999, 999), strict=True):
        a, b = enclose(t)
        require(lo*thousand < a <= b < (lo+1)*thousand, "bad inequality", t)
    # Bounds in thousandths for g and w+6r-9c, in the normalization in the note.
    gain_lo = 8*761+999-1000-6*987
    gain_hi = 8*762+1000-999-6*986
    cost_lo = 999+6*986-9*762
    require(gain_lo > 160 and cost_lo > 55, "insufficient separation")
    require(-6*964 < min(-6*762, -2*762-4*987), "three names")
    require(-8*(986-762)+3*max(0, 2*987-999-964)+4*987-2*761-2*964 < 0, "small groups")
    # Uniform bounds for the budget-dependent family (K=h, d=log(8-1/h)/2).
    require(8*761+999-1000-6000 > 0, "uniform gain")
    require(-8*(986-778)+3*max(0, 2000-999-964)+4000-2*761-2*964 < 0, "uniform excess")
    require(-6*964 < min(-6*778, -2*778-4000), "uniform three names")
    # Every strict inequality in a fixed-head tree has uniform slack.
    r = enclose(Q(5, 2))[1]
    w = enclose(Q(5))[1]
    require(6*964 - max(6*762, 2*762+4*987) > 300, "three-name slack")
    require(-8*(986-762)+3*max(0, 2*987-999-964)+4*987-2*761-2*964 < -500,
            "small one groups")
    require(enclose(Q(3))[0]-r > 8*thousand, "all duplicated")
    require(4*(enclose(Q(5))[0]-r) > 48*thousand, "large one group")
    q5 = min(enclose(Q(14, 5))[0]-r, enclose(Q(28, 5))[0]-w)
    require(q5*20000 > SCALE, "chord endpoints")
    for a in range(1, 4):
        gap = (8-a)*enclose(Q(20, 8-a))[0]-(8-2*a)*r-a*w
        require(gap > 23*thousand, "mixed chord", a)
    return {"gain_A_thousandths_min": gain_lo, "gain_A_thousandths_max": gain_hi,
            "cost_B_thousandths_min": cost_lo}


def payoff(index, s, n):
    b = B[index]
    z = Q(3, s)+2*b*Q(s-n, s)-1-b
    require((z > 0) == (n == 1), "incorrect sign")
    if s == 2*n:
        require(z == Q(3, s)-1, "distinguishable on repeated tables")
    low, high = enclose(4*z)
    return low*s, high*s


def certify(columns, budget, index, early):
    """Maximize wins and utility separately. Include every possibly tied subtree."""
    n = columns.n
    full = (1 << n)-1
    tests = [(c, c) for c in columns.columns[:-3]] + [columns.columns[-3:-1]]

    @cache
    def solve(a, b, left):
        s, k = a.bit_count()+b.bit_count(), (a | b).bit_count()
        choices = []
        if left > 0:
            for j, (m, t) in enumerate(tests):
                x, y = m & a, t & b
                if (x == a and y == b) or (x | y) == 0:
                    continue
                yes, no = solve(x, y, left-1), solve(a ^ x, b ^ y, left-1)
                choices.append((*[yes[i]+no[i] for i in range(5)], j))
        if early or not choices:
            wins = s if k == 1 else 0
            choices.append((*payoff(index, s, k), wins, wins, wins, -1))
        low = max(x[0] for x in choices)
        possible = [x for x in choices if x[1] >= low]
        return (low, max(x[1] for x in possible), min(x[2] for x in possible),
                max(x[3] for x in possible), max(x[4] for x in choices),
                [x[-1] for x in possible])

    lo, hi, least, most, optimal, first = solve(full, full, budget)
    states = solve.cache_info().currsize
    solve.cache_clear()
    require(optimal == (1 << (budget-1))-4, "public optimum")
    require(least == most == (0 if index else optimal), "non-extreme maximizer")
    return dict(cells=states, minimum=least, maximum=most, public=optimal,
                opening_superset=first, value_interval=[lo, hi], scale=SCALE)
