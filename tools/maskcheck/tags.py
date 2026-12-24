"""Certify optimal success and minimum purchases for both core and guarded families, all k >= 3."""

from collections import Counter
from itertools import product

from . import GUARDED, require, tables

E = 64  # e is the last of the seven non-tag bits.
EMPTY = 0, 0, ((0, 0),) * 4


def cells(arms):
    """For every non-tag history, count survivors with zero or one tag still free."""
    for used in reversed(range(128)):
        a, b = (Counter(w & used for w in arm[:-8]) for arm in arms)
        extra = Counter(w & used for w in arms[0][-8:])
        require(extra == Counter(w & used for w in arms[1][-8:]), "guard count")
        for guarded, word in product((False, True), range(128)):
            if word & ~used:
                continue
            other = word ^ (used & E)
            require(b[word] == a[other], "core parity")
            fixed = extra[word] if guarded else 0
            free = a[word] + a[other]
            if fixed + free:
                key = guarded, used, word
                children = [
                    ((guarded, used | t, word), (guarded, used | t, word | t))
                    for t in (1, 2, 4, 8, 16, 32, E)
                    if not used & t
                ]
                yield key, (fixed + a[word], fixed + b[word]), fixed, free, children


def stage(states, h, previous, route, samples):
    """Add one level with h tags left. Store raw, mask or counts, A, B."""
    now = {}
    for key, base, fixed, free, children in states:
        _, used, word = key
        left = h + 4 - used.bit_count()
        if left < 0:
            continue
        a, b = base if h == 0 else (fixed + (free << (h - 1)),) * 2
        u, v = int(a == 1), int(b == 1)
        actions = [((u + v, 0), (u + v, 0), (u, 0), (v, 0))]
        revealed = False
        if left and a + b:
            require(a == b, "unequal prefix counts")
            options = [(now.get(lo, EMPTY), now.get(hi, EMPTY)) for lo, hi in children]
            if h:
                # A positive tag removes the guard rows and reverses e on the core.
                pos = False, used, word ^ (used & E)
                options.append((previous.get(key, EMPTY), previous.get(pos, EMPTY)))
            for (a0, b0, lo), (a1, b1, hi) in options:
                require((a0 + a1, b0 + b1) == (a, b), "mass lost on a split")
                mask = (0 < a1 < a) != (0 < b1 < b)
                require(route or not mask, "unexpected mask disclosure")
                revealed |= mask if route else a1 != b1
                actions.append(
                    tuple(
                        (x + y, p + q - n)
                        for (x, p), (y, q), n in zip(lo, hi, (a + b, a + b, a, b), strict=True)
                    )
                )
        best = tuple(map(max, zip(*actions, strict=True)))
        if revealed:
            require(left == 1 and h < 4, "early disclosure")
            known = tuple(map(sum, zip(best[2], best[3], strict=True)))
            best = best[0], known, best[2], best[3]
        now[key] = a, b, best
        if h >= 4:
            samples[key].append(actions)
    return now


def nonnegative(values):
    """For f(j) = (a*j+b)*2^j + c*j + d, test f(0), Δf(0), Δ²f(0) and 2a."""
    w, x, y, z = values
    second = y - 2 * x + w
    third = z - 3 * y + 3 * x - w
    return min(w, x - w, second, third - second) >= 0


def certify(stages):
    """Prove the lexicographic Bellman identities for every h >= 5, one cell at a time."""
    for view in range(4):
        values = [max(row[view] for row in rows) for rows in stages]  # h = 4,...,8
        for a, b, c, d, e in zip(*values, strict=True):
            require(e == 6 * d - 13 * c + 12 * b - 4 * a, "outside recurrence")
        attained = False
        for action in zip(*stages[1:], strict=True):  # h = 5,...,8
            gaps = [
                (x - row[view][0], p - row[view][1])
                for (x, p), row in zip(values[1:], action, strict=True)
            ]
            success, cost = zip(*gaps, strict=True)
            require(nonnegative(success), "success inequality")
            if any(success):
                require(success[0] > 0 or (success[1] > 0 and cost[0] >= 0), "tie at origin")
            else:
                require(nonnegative(cost), "purchase inequality")
                attained |= not any(cost)
        require(attained, "missing maximizing action")


def prediction(k, family, guarded):
    """Two independent formulas for each family, in the solver's internal order."""
    size = 1 << (k - 1)
    route = family == "routing"
    n = (4 if route else 8) * size + 8 * guarded
    if guarded and k < 5:
        r, rc, f, fc = GUARDED[family][k - 3]
    elif route:
        r = 4 * size + 16 * guarded
        rc = size * (4 * k + 10) + guarded * (4 * size + 4 * k + 76)
        f, fc = 8 * size - 6 * guarded, 2 * n * (k + 1) - 2 * guarded
    else:
        r = 2 * size + 16 * guarded
        rc = 2 * size * (k + 10) + guarded * (18 * size + 84)
        f, fc = 4 * size + 2 * guarded, 2 * n * (k + 1) - 36 * guarded
    known = f // 2, -(fc // 2)
    return n, n, ((r, -rc), (f, -fc), known, known)


def check(family):
    route = family == "routing"
    width, arms = tables(3, family, guarded=True)
    require(width == 7, "base width")
    states = tuple(cells(arms))
    samples = {key: [] for key, *_ in states}
    current = {}
    for h in range(9):
        current = stage(states, h, current, route, samples)
        k = h + 3
        for guarded in (False, True):
            require(
                current[guarded, 0, 0] == prediction(k, family, guarded),
                (family, k, guarded, current[guarded, 0, 0]),
            )
    for rows in samples.values():
        certify(rows)
    return {
        "states": len(states),
        "comparisons": 4 * sum(len(rows[1]) for rows in samples.values()),
        "k_base": 7,
        "k_tail": 8,
        "k_finite_checked": 11,
    }


if __name__ == "__main__":
    for name in ("routing", "balance"):
        print(name, check(name))
