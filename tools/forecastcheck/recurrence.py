"""Exact induction over the number of unread high context bits.

Each component is represented by a*(s*2**s) + b*2**s + c*s + d.
The finite Bellman calculation proposes coefficients. The proof checks
every option's inequality and an attaining option over the full tail.
"""

from __future__ import annotations

from itertools import product

from . import records, require

WIDTH = 7
SPAN = 3**WIDTH
ANCHOR = 11
CAP = ANCHOR + 4
SCALE = 1 << (ANCHOR + 2)
ZERO = (0, 0, 0, 0)
ONE = (0, 0, 0, SCALE)
# The most that all arm-name pairs can pay at order CAP+3, plus one.
UNIT = 2 * ((16 << CAP) + 8) * (CAP + 4) + 1


def totals(k, guarded):
    """Closed forms for the unrestricted lexicographic optima, k >= 3."""
    require(type(k) is int and k >= 3 and type(guarded) is bool, "invalid parameters")
    K = 1 << k
    hits = 2 * K - 3 * guarded
    cost = 2 * K * (k + 1) + (8 * k + 7) * guarded
    raw = [2 * K, K * (2 * k + 5)]
    if guarded:
        raw = {3: [24, 164], 4: [44, 352]}.get(k, [2 * K + 16, K * (2 * k + 7) + 4 * k + 76])
    return {
        "rows": 2 * K + 8 * guarded,
        "left": [hits, cost],
        "right": [hits, cost],
        "raw": raw,
        "counts": [2 * hits, 2 * cost],
        "known": [2 * hits, 2 * cost],
    }


def prefix_penalty(k, guarded):
    """Additional raw purchases when context bits 5 through k-2 are bought first."""
    if k <= 6:
        return 0
    core = 1 << (k + 1)
    return core * (k - 7) + 12 * k + 56 if guarded else core * (k - 6)


def lattice():
    """All partial responses on c0,c1,x,y,z,w,e. Ternary digit 2 is unread."""
    layers = [[] for d in range(WIDTH + 1)]
    allowed = []
    for i, status in enumerate(product(range(3), repeat=WIDTH)):
        mask = sum(1 << j for j, v in enumerate(status) if v != 2)
        ones = sum(1 << j for j, v in enumerate(status) if v == 1)
        support = sum(1 << w for w in range(1 << WIDTH) if w & mask == ones)
        edges = []
        for j, v in enumerate(status):
            if v == 2:
                stride = 3 ** (WIDTH - 1 - j)
                a, b = i - 2 * stride, i - stride
                require(
                    not (allowed[a] & allowed[b]) and allowed[a] | allowed[b] == support,
                    "incorrect permanent split",
                )
                edges.append((a, b))
        allowed.append(support)
        layers[len(edges)].append((i, support, edges))
    require(len(allowed) == SPAN and layers[-1][0][0] == SPAN - 1, "ternary indexing")
    return layers


def signatures():
    """Group the order-three responses by the high-context contribution."""
    answer = []
    for q in range(3):
        _, data = records(3, q == 0)
        masks = []
        for arm in ("left", "right"):
            words = set()
            for w in data[arm]:
                if q:
                    # Insert constant guard bits below e, then adjust for odd parity.
                    w = (w & 15) | (((w >> 4) ^ int(q == 1)) << 6)
                words.add(w)
            require(len(words) == len(data[arm]), "duplicate signature")
            masks.append(sum(1 << w for w in words))
        answer.append(masks)
    return answer


def positive(q):
    """Update the flag after a positive context reading."""
    return (1, 2, 1)[q]


def advance(previous, s, layers, support):
    """Solve all decision states for this s, in increasing remaining budget."""
    result = [[None] * SPAN for _ in range(3)]
    for q, table in enumerate(result):
        for d in range(max(0, 3 - s), WIDTH + 1):
            h = s + d - 3
            if not h:
                # At most three tags are still free. Count ordered completions individually.
                groups = []
                for suffix in range(1 << s):
                    final = q
                    for _ in range(suffix.bit_count()):
                        final = positive(final)
                    groups.append(support[final])
                for i, allowed, _ in layers[d]:
                    a = sum((x & allowed).bit_count() for x, y in groups)
                    b = sum((y & allowed).bit_count() for x, y in groups)
                    u, v = int(a == 1) * UNIT, int(b == 1) * UNIT
                    table[i] = a, b, u, v, u + v, u + v
                continue
            for i, _, edges in layers[d]:
                pairs = [(table[x], table[y]) for x, y in edges]
                if s:
                    pairs.append((previous[q][i], previous[positive(q)][i]))
                n = pairs[0][0][0] + pairs[0][1][0]
                a = b = int(n == 1) * UNIT
                raw = counts = 2 * a
                for low, high in pairs:
                    require(low[0] + high[0] == low[1] + high[1] == n, "unequal masses")
                    require(h == 1 or low[0] == low[1], "early disclosure")
                    a = max(a, low[2] + high[2] - n)
                    b = max(b, low[3] + high[3] - n)
                    raw = max(raw, low[4] + high[4] - 2 * n)
                    counts = max(counts, low[5] + high[5] - 2 * n)
                if h == 1:
                    counts = a + b
                table[i] = n, n, a, b, raw, counts
    return result


def decode(value):
    hits = (value + UNIT - 1) // UNIT
    return hits, hits * UNIT - value


def components(record):
    left, right, *values = record
    require(left == right, "preterminal population")
    return (left, *(z for v in values for z in decode(v)))


def evaluate(p, s):
    a, b, c, d = p
    return ((a * s + b) << s) + c * s + d


def interpolate(values):
    """Use the second forward difference to recover the exponential terms."""
    s = ANCHOR
    data = tuple(SCALE * x for x in values)
    x, y, z, w, _ = data
    delta0 = x - 2 * y + z
    delta1 = y - 2 * z + w
    den = 1 << s
    require(delta0 % den == delta1 % (2 * den) == 0, "nonintegral coefficients")
    a = delta1 // (2 * den) - delta0 // den
    b = delta0 // den - (s + 4) * a
    c = y - x - ((s + 2) * a + b) * den
    d = x - (s * a + b) * den - s * c
    p = a, b, c, d
    require(tuple(evaluate(p, s + i) for i in range(5)) == data, "interpolation mismatch")
    return p


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def minus(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def shift(p):
    """Express f(s-1) as another coefficient vector in s."""
    a, b, c, d = p
    require(a % 2 == b % 2 == 0, "tag substitution needs another denominator")
    return a // 2, (b - a) // 2, c, d - c


def prove_sign(p, strict=False):
    """Sufficient conditions for a nonnegative or positive value on the integer tail."""
    start = ANCHOR + 1
    a, b, _, _ = p
    require(a >= 0 and a * (start + 4) + b >= 0, "second difference", p)
    first = evaluate(p, start)
    require(first >= int(strict) and evaluate(p, start + 1) >= first, "first step", p, strict)


def check_coefficients(coeffs):
    """Symbolic root forms for s=k-3. A single arm's cost is repeated for B."""
    for q in range(3):
        g = int(q == 0)
        population = (0, 16, 0, 8 * g)
        solved = (0, 16, 0, -3 * g)
        cost = (16, 64, 8 * g, 31 * g)
        raw = (0, 16, 0, 16 * g)
        paid = (16, 88 + 16 * g, 4 * g, 88 * g)
        expected = (
            population,
            solved,
            cost,
            solved,
            cost,
            raw,
            paid,
            plus(solved, solved),
            plus(cost, cost),
        )
        require(
            coeffs[q][-1] == tuple(tuple(v * SCALE for v in row) for row in expected),
            "wrong root formula",
            q,
        )


def prove(layers, observed):
    """Induct on s, then on the number of unmeasured permanent tests."""
    prediction = []
    for q in range(3):
        states = []
        for i in range(SPAN):
            points = [components(r[q][i]) for r in observed]
            states.append(tuple(interpolate(f) for f in zip(*points, strict=True)))
        prediction.append(states)
    check_coefficients(prediction)
    tested = 0
    for q in range(3):
        for layer in layers:
            for i, _, edges in layer:
                n, *values = prediction[q][i]
                if n != ZERO and n != ONE:
                    prove_sign(minus(n, ONE), strict=True)
                tags = zip(prediction[q][i], prediction[positive(q)][i], strict=True)
                options = [tuple(shift(plus(left, right)) for left, right in tags)]
                for x, y in edges:
                    children = zip(prediction[q][x], prediction[q][y], strict=True)
                    options.append(tuple(plus(left, right) for left, right in children))
                require(all(row[0] == n for row in options), "population identity")
                # A, B, raw and counts. There are always at least two purchases left
                # in the induction step, so the last two modes share the action rule.
                for mode, arms in enumerate((1, 1, 2, 2)):
                    target, cost = values[mode * 2 : mode * 2 + 2]
                    stop = (0, 0, 0, arms * SCALE) if n == ONE else ZERO
                    charge = n if arms == 1 else plus(n, n)
                    alternatives = [(stop, ZERO)]
                    for row in options:
                        alternatives.append((row[1 + 2 * mode], plus(row[2 + 2 * mode], charge)))
                    require((target, cost) in alternatives, "unattained optimum", q, i, mode)
                    for solved, paid in alternatives:
                        if solved != target:
                            prove_sign(minus(target, solved), strict=True)
                        else:
                            prove_sign(minus(paid, cost))
                        tested += 1
    return tested


def run():
    layers = lattice()
    support = signatures()
    previous = None
    observed = []
    for s in range(CAP + 1):
        previous = advance(previous, s, layers, support)
        for q in range(3):
            answer = totals(s + 3, q == 0)
            expected = (
                answer["rows"],
                *(v for mode in ("left", "right", "raw", "counts") for v in answer[mode]),
            )
            require(components(previous[q][-1]) == expected, "finite root", q, s)
        if s >= ANCHOR:
            observed.append(previous)
    tested = prove(layers, observed)
    return {
        "finite_orders": [3, CAP + 3],
        "classes": 3 * SPAN,
        "scale": SCALE,
        "first_inductive_order": ANCHOR + 4,
        "comparisons": tested,
    }


if __name__ == "__main__":
    print(run())
