"""Small checks of the explicit label function and the majority map Z."""

from collections import Counter
from itertools import combinations, product
from math import isqrt, prod

from . import require


def parity(word: int) -> int:
    return word.bit_count() & 1


def _check_prime(s: int) -> None:
    if s < 3 or any(s % t == 0 for t in range(2, isqrt(s) + 1)):
        raise ValueError("expected an odd prime")


def _majorities(x: int, blocks: int, length: int) -> int:
    if length < 1 or length % 2 != 1:
        raise ValueError("positive odd block length required")
    mask = (1 << length) - 1
    return sum(
        1 << t for t in range(blocks) if ((x >> (t * length)) & mask).bit_count() > length // 2
    )


def _moments(majority: int, s: int) -> tuple[int, ...]:
    # Sum columns of the matrix whose rows have exponents 1 through 5.
    terms = [t for t in range(s) if (majority >> t) & 1]
    return tuple(sum(pow(t, k, s) for t in terms) % s for k in range(1, 6))


def labels(x: int, s: int) -> tuple[int, int]:
    """Return (lambda, j) on the s**4-bit address, numbering bits from zero."""
    _check_prime(s)
    if x < 0 or x.bit_length() > s**4:
        raise ValueError("address outside the cube")
    u = _moments(_majorities(x, s, s**3), s)
    return int(u[4] < (s - 1) // 2), sum(u[k] * s**k for k in range(4))


def forms(d: int, q: int) -> tuple[int, ...]:
    return tuple(range(1, 2 * (d + q - 1), 2))


def z_word(y: int, d: int, q: int) -> int:
    """Pack the other address first, followed by the q-1 payload bits."""
    if d < 1 or q < 2 or y < 0 or y.bit_length() > q - 2:
        raise ValueError("invalid dimensions or auxiliary word")
    r = 1 + (d + q - 2).bit_length()
    length = (q - 2) // r
    length -= int(length % 2 == 0)
    majority = _majorities(y, r, length)
    return sum(parity(majority & form) << i for i, form in enumerate(forms(d, q)))


def _constant_blocks(word: int, count: int, length: int) -> int:
    return sum(((1 << length) - 1) << (t * length) for t in range(count) if (word >> t) & 1)


def _addresses(s: int) -> dict:
    # Try every majority vector on constant blocks. A second evaluation
    # builds each residue by repeated multiplication, then uses Horner order.
    length = s**3
    observed = Counter()
    for majority in range(1 << s):
        x = _constant_blocks(majority, s, length)
        u = [0] * 5
        for t in range(s):
            if (majority >> t) & 1:
                power = 1
                for k in range(5):
                    power *= t
                    u[k] = (u[k] + power) % s
        j = 0
        for digit in reversed(u[:4]):
            j = s * j + digit
        pair = labels(x, s)
        require(pair == (int(2 * u[4] < s - 1), j), "address labels differ")
        require(0 <= j < s**4, "address index")
        require(labels(x ^ (1 << j), s) == pair, "regular neighbor")
        observed[pair] += 1

    # A partial block near the threshold distinguishes majority from parity.
    half = length // 2
    few = ((1 << half) - 1) << length
    many = few | (1 << (length + half))
    require(labels(few, s)[1] == 0, "minority at t=1")
    require(labels(many, s)[1] == sum(s**k for k in range(4)), "majority at t=1")
    return {
        "prime": s,
        "address_bits": s**4,
        "majority_vectors": sum(observed.values()),
        "different_labels": len(observed),
        "lambda_one_vectors": sum(n for (lam, _), n in observed.items() if lam),
        "first_nonconstant_block": list(labels(many, s)),
    }


def _frequencies() -> dict:
    # At s=7 every polynomial of degrees 1 through 5 can be enumerated.
    s = 7
    power = [[pow(t, k, s) for k in range(1, 6)] for t in range(s)]
    hist = Counter()
    for w in product(range(s), repeat=5):
        if not any(w):
            continue
        values = [sum(x * y for x, y in zip(w, u)) % s for u in power]
        preimages = max(Counter(values).values())
        require(preimages <= 5, "a residue had too many preimages")
        hist[preimages] += 1
    require(sum(hist.values()) == s**5 - 1, "missing nonzero character")
    require(max(hist) == 5, "degree-five case untested")

    # A constant term alone would invalidate this preimage bound.
    constant = [1] * s
    require(max(Counter(constant).values()) > 5, "constant negative control")

    # Check the independent-factor calculation exactly, before evaluating
    # at a root of unity. Compare integer coefficient vectors modulo X^s-1.
    weights = [(4 - (t % 3), 1 + (t % 3)) for t in range(s)]
    directions = [(1, 0, 0, 0, 0), (0, 0, 0, 0, 1), (6, 2, 5, 1, 4)]
    for w in directions:
        direct = Counter()
        for m in range(1 << s):
            residue = sum(a * b for a, b in zip(w, _moments(m, s))) % s
            direct[residue] += prod(row[(m >> t) & 1] for t, row in enumerate(weights))
        convolved = Counter({0: 1})
        for t, (zero, one) in enumerate(weights):
            step = sum(a * b for a, b in zip(w, power[t])) % s
            nxt = Counter()
            for value, count in convolved.items():
                nxt[value] += zero * count
                nxt[(value + step) % s] += one * count
            convolved = nxt
        require(direct == convolved, "conditional character product")
        require(sum(direct.values()) == 5**s, "biased majority mass")
    return {
        "prime": s,
        "nonzero_characters": sum(hist.values()),
        "max_preimage_histogram": {str(k): v for k, v in sorted(hist.items())},
        "constant_control_preimages": len(constant),
        "weighted_convolutions": len(directions),
    }


def _check_z() -> dict:
    d = q = 3**4
    r = 1 + (d + q - 2).bit_length()
    length = (q - 2) // r
    length -= int(length % 2 == 0)
    image = []
    for m in range(1 << r):
        y = _constant_blocks(m, r, length)
        actual = z_word(y, d, q)
        expected = sum(((m & 1) ^ parity(i & (m >> 1))) << i for i in range(d + q - 1))
        require(actual == expected, "packed Z word")
        image.append(actual)
    require(len(set(image)) == 1 << r, "incomplete Z image")
    candidates = (0, 1, d - 1, d, d + 1, d + q - 2)
    for triple in combinations(candidates, 3):
        counts = Counter(tuple((w >> t) & 1 for t in triple) for w in image)
        require(len(counts) == 8 and len(set(counts.values())) == 1, "biased Z triple")
    for j in range(q - 2):
        require(z_word(1 << j, d, q) == image[0], "regular y flip")
    half = (1 << (length // 2)) - 1
    require(
        z_word(half, d, q) != z_word(half + (1 << (length // 2)), d, q),
        "margin-one negative control",
    )
    return {
        "address_bits": d,
        "payload_bits": q,
        "majority_bits": r,
        "block_length": length,
        "image_size": len(set(image)),
        "regular_single_flips": q - 2,
        "margin_one_change_detected": True,
    }


def inspect_labels() -> dict:
    return {
        "labels": [_addresses(s) for s in (3, 5, 7)],
        "polynomials": _frequencies(),
        "Z": _check_z(),
    }
