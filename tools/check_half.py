"""Bounded independent tests for the half-gap proof. Run with python3 -B -S.

Only standard library, no imports from the author's checker or oracle. All
inequalities are exact. The toy transcript and local checks isolate lemmas.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, isqrt, prod
import json


def address_match():
    # R=3 permits nontrivial raw majorities. y=0 cancels exactly on
    # one-bit subcubes, hence also on any larger incomplete subcube.
    records = []
    for raw in range(4096):
        i, j, ell, c = [int(((raw >> (3 * t)) & 7).bit_count() >= 2) for t in range(4)]
        a = 2 * i + j
        d0 = {(a + k) % 4 for k in (0, 1)}
        offsets = ((1,), (1, 2))[ell] if c else ((2,), (0, 1))[ell]
        d1 = {(a + k) % 4 for k in offsets}
        if c:
            assert (a + 1) % 4 in d0 & d1
        records.append((raw.bit_count() % 2, c, [sum(1 << k for k in s) for s in (d0, d1)]))
    for raw, (h, c, _) in enumerate(records):
        assert h ^ c == h ^ 1 ^ (1 - c)  # y=1
        for bit in range(12):
            assert h != records[raw ^ (1 << bit)][0]
    trials = 0
    for selected in range(16):
        buckets = defaultdict(lambda: [[], []])
        for raw, (_, c, ds) in enumerate(records):
            key = tuple(bool(selected & s) for s in ds)
            buckets[key][c].append(raw)
        for A, B in buckets.values():
            assert len(A) == len(B)
            for left, right in ((A, B), (B, A)):
                for i, j in zip(left, right):
                    h, c, d = records[i]
                    hp, cp, dp = records[j]
                    for y, z, nz in product(range(2), repeat=3):
                        old = selected & d[z] if y * nz else 0
                        new = selected & dp[z] if y * nz else 0
                        assert bool(old) == bool(new)
                        if old:
                            # The proof uses identity on positive membership.
                            assert y == 1 and h ^ c == h ^ 1 ^ (1 - c)
                        else:
                            assert (h ^ (c * y)) ^ (hp ^ 1 ^ ((1 - cp) * y)) == (1 ^ h ^ hp)
                        trials += 1
    return dict(raw_addresses=len(records), zero_or_positive_trials=trials)


def adversarial_pivots():
    # L=32 and t=5 extra. Construct one degree-ten polynomial and
    # competitors whose points of collision saturate the union bound.
    p, q = 2053, 2 * 32 + 3 + 2 * 5
    assert all(p % d for d in range(2, isqrt(p) + 1))
    M = p**8 * (p**2 + 32 + 24)
    polys = [[0] * 10 + [1]]
    for j in range(q - 1):
        coeffs = [1]
        for root in range(10 * j, 10 * j + 10):
            temp = [0] * (len(coeffs) + 1)
            for k, coeff in enumerate(coeffs):
                temp[k] -= coeff * root
                temp[k + 1] += coeff
            coeffs = temp
        polys.append([(-c) % p for c in coeffs[:-1]])
    indices = [sum(c * p**i for i, c in enumerate(coeffs)) for coeffs in polys]
    assert len(set(indices)) == q and min(indices) >= 0 and max(indices) < M
    private = [0] * q
    for a in range(p):
        values = []
        for coeffs in polys:
            v = 0
            for c in reversed(coeffs):
                v = (v * a + c) % p
            values.append(v)
        freq = Counter(values)
        for j, v in enumerate(values):
            private[j] += int(freq[v] == 1)
    assert min(private) == private[0] == p - 10 * (q - 1)
    return dict(p=p, Q=q, private_min=min(private), max_collisions=p - min(private))


def bank_transcripts():
    # R=225. Two majorities (z, K) are revealed. Seven auxiliary
    # majorities control eight fake positions (seven direct bits and
    # their parity). Every <=7 fake bits are jointly fair. Some actual
    # raw positions are inside those very auxiliary strings.
    R, Q = 225, 4
    groups = (0, 0, 1, 1, 2, 2, 3, 4)
    den = 1 << (R - 1)

    @cache
    def count(majority, observations):
        j = len(observations)
        k = sum(observations)
        return sum(comb(R - j, i) for i in range(R - j + 1) if int(2 * (i + k) > R) == majority)

    limit = F(1 + 2 * F(1, isqrt(R))) ** Q
    maxratio, mixed_ratio, total, overlaps = F(0), F(0), 0, 0
    # A choice of history fixes all queried indices and their answers.
    # Test all choices, hence all orders and adaptive paths on these positions.
    for length in range(Q):
        for tests in combinations(range(16), length):
            real = [t for t in tests if t < 8]
            fake = [t - 8 for t in tests if t >= 8]
            touched = sorted(set(groups[i] for i in real))
            for fixed in product(range(2), repeat=2):
                patterns = Counter()
                for t in product(range(2), repeat=7):
                    f = t + (sum(t) % 2,)
                    signs = fixed + t
                    for x in product(range(2), repeat=len(real)):
                        ways = prod(
                            count(signs[g], tuple(v for i, v in zip(real, x) if groups[i] == g))
                            for g in touched
                        )
                        patterns[x + tuple(f[i] for i in fake)] += ways
                assert sum(patterns.values()) == (1 << 7) * den ** len(touched)
                ratio = F(max(patterns.values()) * (1 << length), sum(patterns.values()))
                assert ratio <= limit
                maxratio = max(maxratio, ratio)
                total += len(patterns)
                if set(real) & set(fake):
                    overlaps += len(patterns)
                    mixed_ratio = max(mixed_ratio, ratio)
    # Duplicating a fake bit would violate the comparison for its equal pair.
    assert 2 > limit
    return dict(
        answer_patterns=total,
        overlapping_labels=overlaps,
        max_ratio=float(maxratio),
        max_overlap_ratio=float(mixed_ratio),
        bound=float(limit),
    )


def early_stop():
    # The full list is constant. A list stopped on the first active
    # attempt need not be independent of the hidden index.
    indices = tuple(range(3))
    stopped = [indices[: k + 1] for k in range(4)]
    assert len(set(stopped)) == 3
    return dict(full_list=indices, first_hit_lists=stopped)


def adaptive_bias():
    # Hard blocks only. State is the live support on (00,01,10,11).
    # Each useful single membership isolates 10 or 11. The parity splits
    # 01,10 from 00,11. The first informative local probe is free.
    @cache
    def solve(state, remaining):
        count = prod(a.bit_count() for a in state)
        bias = abs(prod((a & 3).bit_count() - (a & 12).bit_count() for a in state))
        good = (count + bias) // 2
        for i, a in enumerate(state):
            price = int(a != 15)
            if price > remaining:
                continue
            for response in (4, 8, 6):
                parts = (a & response, a & ~response)
                if all(parts):
                    good = max(
                        good,
                        sum(
                            solve(
                                tuple(sorted(state[:i] + (x,) + state[i + 1 :])), remaining - price
                            )
                            for x in parts
                        ),
                    )
        return good

    examples = {}
    for n in range(9):
        for extra in range(4):
            prob = F(solve((15,) * n, extra), 4**n)
            assert prob <= (1 + 3**extra * F(2, 3) ** n) / 2
            if not extra:
                assert prob == (1 + F(1, 2) ** n) / 2
            if n == 8:
                examples[extra] = str(prob)
    return dict(states=solve.cache_info().currsize, optimal_guess_eight_hard=examples)


def witness():
    old = [0, 1, 2, 3, 8, 9, 18, 19, 21, 26, 27, 29, 30, 31]
    a, b = [], []
    for x in old:
        answers = [x.bit_count() % 2] if x < 4 else [1] if x >= 30 else [0, 1]
        for e in answers:
            a.append(x + 32 * e)
            b.append(x + 32 * (e ^ (x < 26)))
    assert len(set(a)) == len(set(b)) == len(a) == 22
    for batch in range(64):
        ca, cb = (Counter(w & batch for w in table) for table in (a, b))
        if batch.bit_count() <= 2:
            assert ca == cb
        assert sorted(ca.values()) == sorted(cb.values())
        assert all((ca[x & batch] == 1) == (cb[y & batch] == 1) for x, y in zip(a, b))
    return a, b


def direct(tables, caps=None, shared=None):
    # Ordinary leaf-count DP on explicitly enumerated full Cartesian rows.
    # Never factors the surviving set into devices.
    words = [sum(w << (6 * i) for i, w in enumerate(row)) for row in product(*tables)]
    columns = [
        sum(1 << j for j, w in enumerate(words) if (w >> i) & 1) for i in range(6 * len(tables))
    ]

    @cache
    def best(live, remaining, total):
        if live.bit_count() == 1:
            return 1
        if not total:
            return 0
        value = 0
        for j, mask in enumerate(columns):
            index = j // 6
            if not remaining[index]:
                continue
            hit = mask & live
            if hit and hit != live:
                next_caps = list(remaining)
                next_caps[index] -= 1
                value = max(
                    value,
                    best(hit, tuple(next_caps), total - 1)
                    + best(live ^ hit, tuple(next_caps), total - 1),
                )
        return value

    caps = caps or (6,) * len(tables)
    answer = best((1 << len(words)) - 1, caps, sum(caps) if shared is None else shared)
    best.cache_clear()
    return answer


def cap_dp():
    a, b = witness()
    assert direct((a,), (3,)) == 4 and direct((b,), (3,)) == 3
    results = {}
    for name, x, y in (("AA", a, a), ("AB", a, b), ("BB", b, b)):
        for caps in ((2, 4), (3, 3), (4, 3)):
            capped = direct((x, y), caps)
            assert capped == direct((x,), caps[:1]) * direct((y,), caps[1:])
            if caps == (3, 3):
                pooled = direct((x, y), shared=6)
                assert pooled >= capped
                results[name] = dict(capped=capped, pooled=pooled)
    assert any(r["pooled"] > r["capped"] for r in results.values())
    return results


def ceil_div(n, d):
    return (n + d - 1) // d


def finite_bounds(L, d):
    # Alternative upper rounding. Bound the likelihood by a geometric
    # series, then round all tiny tail terms UP before taking powers.
    p = 64 * L + 1
    while any(p % k == 0 for k in range(2, isqrt(p) + 1)):
        p += 2
    r = 4 * ceil_log(L + 1)
    s = isqrt(L)
    t = (d - 1) * s
    D = L // 32
    Q = 2 * L + 3 + 2 * t
    S = p * p + L + r
    M = p**8 * S
    assert M < p**11 and 10 * (Q - 1) < p and p**8 >= 2 * Q and Q <= M
    rho = F(1, p**4)
    gamma = F(L, 1 << r)
    # A sufficient inequality for (M+1)*2**(p**2-M) <= 1/p**4.
    assert ((M + 1) * p**4).bit_length() < M - p * p
    scale = 10**30
    tail = F(ceil_div(3**D * 11**L * scale, 12**L), scale)
    likelihood = 1 / (1 - 2 * Q * rho)
    assert 0 < 2 * Q * rho < 1 and D > 2 + t
    cap = (
        (r + 3) * gamma
        + (1 + 16 * L + 2 * S) * rho
        + F(1, 2 ** (D - t - 2))
        + likelihood * (F(L + 2 + t, 2**r) + (1 + tail) / 2)
    ) / (1 - rho)
    pooled = cap**d + (F(d, 2**s) / (1 - rho) if d > 1 else 0)
    low = (1 - 2 * gamma) ** d
    gap = low - pooled
    assert 0 < gap <= 1 - F(1, 2**d)
    units = 10**12
    return dict(
        L=L,
        p=p,
        d=d,
        cap_extra=t,
        lower_A_ppt=int(units * low),
        upper_B_ppt=ceil_div(pooled.numerator * units, pooled.denominator),
        lower_gap_ppt=int(units * gap),
    )


def ceil_log(n):
    i = 0
    while 2**i < n:
        i += 1
    return i


if __name__ == "__main__":
    assert __debug__
    results = {
        f.__name__: f()
        for f in (
            address_match,
            adversarial_pivots,
            bank_transcripts,
            early_stop,
            adaptive_bias,
            cap_dp,
        )
    }
    results["finite_bounds"] = [
        finite_bounds(n, d) for n, d in ((1024, 1), (4096, 2), (9216, 3), (16384, 4))
    ]
    print(json.dumps(results, indent=2))
