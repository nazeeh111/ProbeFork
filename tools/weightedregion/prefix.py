"""Independent fixed-prefix witness verification with signed masses on bit masks.

Unlike the direct polynomial implementation, this program records every choice
available at a Y cell, then tests those same choices on X cells. It uses no
simulator or calls to the other implementation.
"""

import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path


def sums(weights):
    """Signed mass of each subset of the indexed classes, including the empty set."""
    totals = [0]
    for w in weights:
        totals += [v + w for v in totals]
    return totals


def row_y(cap, symmetric):
    """Classes ordered as A heavy, A 01 pair, A 00, B heavy and three B units."""
    total = sums([cap, 1, 1, 1, -cap, -1, -1, -1])
    if symmetric:
        # B units are 10,10,00. Fix s on heavy A and B 10, t on heavy B and A 01.
        i, j = 0b01100001, 0b00010110
        s_choices = [s for s in range(256) if s & i == 0b01000000]
        t_choices = [t for t in range(256) if t & j == 0b00000100]
        assert len(s_choices) == len(t_choices) == 32
    else:
        # B units are 10,00,00. Set s=j and orient t on the two A 01 sites.
        i, j = 0b00110001, 0b00010110
        s_choices = [j]
        t_choices = [t for t in range(256) if t & 0b110 == 0b100]
    for s, t in product(s_choices, t_choices):
        yield total, i, j, s, t


def row_x(cap, d, j_difference):
    """All ordered two-class arms with common total and disjoint splitters."""
    allowed = [m for m in range(16) if m & 3 in (0, 3) or m >> 2 in (0, 3)]
    for a, b, c in product(range(1, cap + 1), repeat=3):
        last = a + b - c
        if 1 <= last <= cap:
            total = sums([a, b, -c, -last])
            ii = [m for m in allowed if total[m] == d]
            jj = [m for m in allowed if total[m] == j_difference]
            for i, j, s, t in product(ii, jj, allowed, allowed):
                yield total, i, j, s, t


def strategy(d, ell, upper):
    if d <= 1:
        return "rows"
    if abs(ell) > d or abs(upper) > d:
        return "large"
    if ell != -1:
        return "root"
    if upper != 1:
        return "root-reversed"
    return "interpolate"


def vanishes(case, choice, total, i, j, s, t):
    """Test membership in the polynomial's zero set, using integer arithmetic."""
    d = total[i]
    v = total[i & s]
    if case == "root":
        return v in (0, d, total[s], total[s] + d)
    if case == "root-reversed":
        return total[j & t] in (0, -d, total[t], total[t] - d)
    if case == "interpolate":
        z = total[i & t]
        return v in (0, d - 1) or d - v in ((d + 1) * z, (d + 1) * (z - d))
    if v in (0, d):
        return True
    u = total[t & ~i]
    if choice == "split":
        return u in (0, -d)
    w = total[j & t & ~i]
    if choice == "zero":
        return w == 0
    assert choice == "determinant"
    return total[j & ~i] * u == -d * w


def census(cap, symmetric):
    y, x = Counter(), Counter()
    by_constants = defaultdict(set)
    for args in row_y(cap, symmetric):
        total, i, j, s, t = args
        d = total[i]
        kind = strategy(d, total[s], total[t])
        assert d == (cap - 2 if symmetric else -1)
        if d == 0:
            choice = "zero"
        elif symmetric and total[t & ~i] == 1:
            choice = "split"
        else:
            choice = "determinant"
        key = tuple(total[m] for m in (i, j, s, t))
        by_constants[key].add(choice)
        assert not vanishes(kind, choice, *args)
        y[kind] += 1
    checked = 0
    for args in row_x(cap, cap - 2 if symmetric else -1, 2 - cap):
        total, i, j, s, t = args
        key = tuple(total[m] for m in (i, j, s, t))
        kind = strategy(key[0], key[2], key[3])
        x[kind] += 1
        choices = by_constants.get(key)
        if choices:
            # Hold the branch choice fixed from its distinguished Y cell.
            for choice in choices:
                assert vanishes(kind, choice, *args)
            checked += 1
    assert checked
    return {"X": dict(x), "Y": dict(y)}, checked


def main():
    expected = json.loads(Path(__file__).with_name("receipts").joinpath("degree4.json").read_text())
    by_weight = {}
    symmetric_x = symmetric_y = 0
    for cap in (2, 3, 4, 5, 6, 7, 8, 11):
        both, checked = census(cap, True)
        if cap >= 4:
            assert both == expected[str(cap)]
            symmetric_x += sum(both["X"].values())
            symmetric_y += sum(both["Y"].values())
        asym, asym_checked = census(cap, False)
        by_weight[cap] = {
            "symmetric_Y": sum(both["Y"].values()),
            "compatible_X": checked,
            "asymmetric_Y": sum(asym["Y"].values()),
            "asym_compatible_X": asym_checked,
        }
    return {
        "cross_checked_symmetric_X": symmetric_x,
        "cross_checked_symmetric_Y": symmetric_y,
        "fixed_choice_checks": by_weight,
    }
