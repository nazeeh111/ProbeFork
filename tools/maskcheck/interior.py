"""Both gains positive on the weighted frontier at every W>=2, k>=2."""

from collections import Counter

from . import require
from .direct import project, solve
from .narrow import VIEWS, coefficients


def base(special, *, weaken=False):
    """Affine response-class weights. Base W=2 fixed, or W=3 with slope one."""
    unit = 1, 0
    heavy = (2, 0) if special else (3, 1)
    marker = unit if special else (1, 1)
    shared = marker if weaken else heavy
    low = ((1, 2, 4, 6), (3, 1, 4, 0) if special else (2, 1, 4, 5))
    for p, payload in enumerate(low):
        for j, x in enumerate(payload):
            a = x | (p << 4)
            yield a, a ^ 16, unit if j else heavy
    for p, x in enumerate((4, 1) if special else (1, 2)):
        a = 8 | ((1 - p) << 4)
        yield a, a ^ 16, shared
        yield a | x, (a | x) ^ 16, marker


def totals(weight):
    """N per setting, then pooled raw, mask, counts, known on A and known on B."""
    if weight == 2:
        return 16, 10, 16, 20, 10, 10
    n = 6 * weight + 2
    r = 6 * weight - 4
    m = 10 * weight - 8
    return n, r, m, 2 * r, r, r


def affine(special):
    rows = tuple(base(special))
    data = coefficients(rows, 5)
    pop = (sum(x for _, _, (x, _) in rows), sum(y for _, _, (_, y) in rows))
    for j in (0, 1):
        w = 2 if special else 3 + j
        result = tuple(data[key][0] + j * data[key][1] for key in VIEWS)
        require((pop[0] + j * pop[1], *result) == totals(w), "wrong affine values")
        r, m, c, a, b = result
        require(
            r < m < c == a + b and w * (m - r) + (w + 3) * (c - m) == w * totals(w)[0], "frontier"
        )
    return data


def expand(k, weight):
    """Parity extension with k-2 new positions starting at bit four."""
    size = 1 << (k - 2)
    scale = max(weight - 3, 0)
    names = []
    for tag in range(size):
        for a, _, (u, v) in base(weight == 2):
            high = ((a >> 4) ^ (tag.bit_count() & 1)) * (size << 4)
            names.extend([(a & 15) | (tag << 4) | high] * (u + v * scale))
    e = size << 4
    return tuple(names), tuple(x ^ e for x in names)


def finite(k, weight):
    arms = expand(k, weight)
    width = k + 3
    classes = tuple(map(Counter, arms))
    require(all(max(c.values()) == weight for c in classes), "wrong maximum class size")
    parts = {}
    first = width + 1
    for purchased in range(1 << width):
        a, b = (project(c, purchased) for c in classes)
        require(sorted(a.values()) == sorted(b.values()), "batch profile")
        require(
            all(a[x & purchased] == b[y & purchased] for x, y in zip(*arms, strict=True)),
            "named diagnosis",
        )
        if a.keys() != b.keys() or any(a[x][0] != b[x][0] for x in a):
            first = min(first, purchased.bit_count())
        parts[purchased] = a, b
    require(first == k + 1, "wrong labeled matching order")
    values, signals = solve(width, parts, k)
    require(signals == {(1, k), (2, k)}, "disclosure timing")
    got = len(arms[0]), *(x for x, _ in values)
    expected = tuple(x << (k - 2) for x in totals(weight))
    require(got == expected, (k, weight, got, expected))


def main():
    fixed = affine(True)
    regular = affine(False)
    # Lowering the shared weight to W-2 preserves the two pure designs'
    # marginals between settings but admits four extra raw successes.
    weak = coefficients(tuple(base(False, weaken=True)), 5)
    require(weak["raw"] == [14, 6], "weak control")
    for k in (2, 3, 4):
        for weight in (2, 3, 4, 10):
            finite(k, weight)
    print("Affine pairs are [base successes, slope].")
    print("W = 2", fixed)
    print("W >= 3, base W = 3", regular)
    print("Verified 12 explicit parity extensions and the weakened-weight control")


if __name__ == "__main__":
    main()
