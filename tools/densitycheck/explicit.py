"""Exact small-field character sums and the uniform-shear Gram identity."""

from itertools import product

from . import parity, require


def _field(poly: int) -> list[list[int]]:
    q = 1 << (poly.bit_length() - 1)

    def multiply(x, y):
        out = 0
        while y:
            if y & 1:
                out ^= x
            y >>= 1
            x <<= 1
            if x & q:
                x ^= poly
        return out

    table = [[multiply(x, y) for y in range(q)] for x in range(q)]
    require(all(set(row) == set(range(q)) for row in table[1:]), "singular multiplier")
    return table


def _characters(table, length):
    # Shrink the auxiliary field to Q for enumeration but retain the powering map.
    q = len(table)
    hist = [0] * (1 << length)
    roots = [0] * len(hist)
    for z in range(q):
        powers = [1]
        for _ in range(1, length):
            powers.append(table[powers[-1]][z])
        for v in range(q):
            word = sum(parity(v & p) << j for j, p in enumerate(powers))
            hist[word] += 1
        for frequency in range(1, len(hist)):
            value = 0
            for j, p in enumerate(powers):
                if (frequency >> j) & 1:
                    value ^= p
            roots[frequency] += value == 0

    coefficients = []
    for frequency in range(1, len(hist)):
        coeff = sum((-1 if parity(w & frequency) else 1) * n for w, n in enumerate(hist))
        require(coeff == q * roots[frequency], "character differs from root count")
        require(coeff <= (length - 1) * q, "powering bias bound")
        coefficients.append(coeff)
    return {
        "dimension": length,
        "entries": q * q,
        "nontrivial_characters": len(coefficients),
        "largest_character_sum": max(coefficients),
        "largest_root_count": max(roots),
    }


def _shears(table):
    q = len(table)
    points = list(product(range(q), repeat=2))[1:]  # nonzero differences
    p_index = {p: i for i, p in enumerate(points)}
    first = [[p_index[u ^ table[a][v], v] for u, v in points] for a in range(q)]
    second = [[p_index[u, v ^ table[a][u]] for u, v in points] for a in range(q)]
    require(all(len(set(p)) == len(points) for p in first + second), "shear not bijective")

    # After averaging the first shear, f equals a[v] off the horizontal axis
    # and b[u] on that axis. Check the orbit of each point directly.
    for j, (u, v) in enumerate(points):
        images = {p[j] for p in first}
        expected = {p_index[x, v] for x in range(q)} if v else {j}
        require(images == expected, "first-shear orbit")

    def dot(f, g):
        return sum(x * y for x, y in zip(f, g, strict=True))

    # Span the entire mean-zero image. The final b coordinate enforces mean zero.
    basis = []
    for j in range(2 * q - 3):
        free = [int(j == k) for k in range(2 * q - 3)]
        a = [0] + free[: q - 1]
        b = [0] + free[q - 1 :]
        b.append(-q * sum(a) - sum(b))
        f = [a[v] if v else b[u] for u, v in points]
        require(sum(f) == 0, "mean-zero image basis")
        h = [sum(f[p[k]] for p in second) for k in range(len(f))]
        basis.append((f, h, sum(a)))

    # h = Q T_2 f. Testing the bilinear identity on every basis pair checks
    # the operator inequality for all linear combinations, including cross terms.
    for (f, h, a_sum), (g, k, c_sum) in product(basis, repeat=2):
        residual = q * dot(f, g) - dot(h, k)
        require(residual == q * (q + 1) * a_sum * c_sum, "shear Gram identity")
    return {
        "nonzero_differences": len(points),
        "image_dimension_at_mean_zero": len(basis),
        "ordered_Gram_checks": len(basis) ** 2,
        "squared_contraction_bound": f"1/{q}",
    }


def inspect_explicit() -> list[dict]:
    checks = []
    for poly in (0b111, 0b1011, 0b10011):
        table = _field(poly)
        ell = poly.bit_length() - 1
        checks.append(
            {
                "Q": len(table),
                "binary_modulus": poly,
                "powering": [_characters(table, b) for b in (ell, 2 * ell)],
                "uniform_shears": _shears(table),
            }
        )
    return checks
