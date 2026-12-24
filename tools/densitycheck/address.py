"""Enumerate all U rows in a four-position shift example and count their projections."""

from collections import Counter
from itertools import product

from . import parity, require

N, D, JG = 4, 10, 4
PRIMARY = 1 << JG
LOW = (1 << (JG + 1)) - 1


def _sigma(x: int) -> int:
    offset = 1
    for c in range(N):
        if x & (1 << c):
            offset ^= c
    return offset


def _odd(x: int) -> int:
    return parity(x & ((1 << N) - 1))


def _read(pair, template, adaptive):
    """Choose each copy before seeing its answer. Adaptive reads use previous parity."""
    y = choices = 0
    for j in range(JG + 1):
        i = ((template >> j) & 1) ^ (parity(y) if adaptive else 0)
        y |= pair[i] & (1 << j)
        choices |= i << j
    return y, choices


def _projected(stratum) -> dict:
    checks = 0
    for template, adaptive in product(range(LOW + 1), (False, True)):
        e_count, r_count = Counter(), Counter()
        for i, z, e, r in stratum:
            e_count[i, _read(e, template, adaptive)[0], z] += 1
            r_count[i, _read(r, template, adaptive)[0], z] += 1
        for y, z in product(range(LOW + 1), range(N)):
            _, choices = _read((y, y), template, adaptive)
            for i in (0, 1):
                key = i, y, z
                if _odd(y):
                    own = sum(((choices >> j) & 1) == i for j in range(N))
                    expected_e = 0
                    expected_r = own * (z == _sigma(y))
                else:
                    shift_index = z ^ _sigma(y)
                    expected_e = 1
                    expected_r = int(((choices >> shift_index) & 1) != i)
                require(e_count[key] == expected_e, "E preimage count")
                require(r_count[key] == expected_r, "R preimage count")
                checks += 1
            # When e is unknown a projected G address has exactly one R companion.
            total = r_count[0, y, z] + r_count[1, y, z]
            require(total == (N * (z == _sigma(y)) if _odd(y) else 1), "unknown e")
    return {"fixed_templates": LOW + 1, "adaptive_templates": LOW + 1, "cases": checks}


def inspect_address() -> dict:
    # Two one-bit majority blocks give g_0(z)=z. The marker permutation is
    # the transposition at odd weight and the identity at even weight.
    marker, raw = Counter(), Counter()
    by_source = {}
    strata = {}
    for x, z, v in product(range(1 << D), range(N), range(2)):
        if _odd(x):
            continue
        w = z ^ _sigma(x)
        y_code = ((w >> 1) | ((w & 1) << 1)) if parity(w) else w
        t = v ^ parity(x & ~PRIMARY) ^ parity(z)
        e = x, x ^ PRIMARY
        for i in (0, 1):
            r = tuple(bit ^ ((i == j) << w) for j, bit in enumerate(e))
            require(_odd(r[i]) and _sigma(r[i]) == z, "incorrect R target")
            for pair in (e, r):
                marker[i, pair[i], y_code, t] += 1
                raw[i, pair[i], z, v] += 1
                require(all((a & ~LOW) == (x & ~LOW) for a in pair), "exterior change")
            by_source[i, x, z, v] = t, y_code, e, r
            # Every external address and v gives the same low-bit projection problem.
            restricted = (i, z, tuple(a & LOW for a in e), tuple(a & LOW for a in r))
            strata.setdefault((x & ~LOW, v), Counter())[restricted] += 1

    for (i, x, z, v), (t, y_code, e, r) in by_source.items():
        paired = t, y_code, tuple(a ^ PRIMARY for a in e), tuple(a ^ PRIMARY for a in r)
        require(by_source[i, x ^ PRIMARY, z, v] == paired, "simultaneous primary toggle")

    hist = Counter()
    for i, y, z, v in product(range(2), range(1 << D), range(N), range(2)):
        require(marker[i, y, z, v] == 1, "marker pair is not bijective")
        count = raw[i, y, z, v]
        require(count == (N * (z == _sigma(y)) if _odd(y) else 1), "raw multiplicity")
        if _odd(y):
            hist[count] += 1
    require(hist[0] > 0 and hist[N] > 0, "per-payload uniformity control")
    first = strata[0, 0]
    require(all(n == 1 for n in first.values()), "within-stratum collision")
    require(all(part == first for part in strata.values()), "stratum reduction")
    return {
        "n": N,
        "address_width": D,
        "U_rows": 2 * len(by_source),
        "multiplicity_per_label_address_and_marker_pair": 1,
        "W_raw_multiplicity_histogram": {str(k): v for k, v in sorted(hist.items())},
        "identical_strata": len(strata),
        "projection_counts_per_stratum": _projected(first),
    }
