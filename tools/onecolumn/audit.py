"""Replay local identities and finite single-column examples without statistical estimates."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import comb
from random import Random

from .bank import BankPair, bound


def check(test: bool, context: str) -> None:
    if not test:
        raise ValueError(context)


def truth_word(pair: BankPair, row: int, arm: str) -> int:
    """An independent reading implementation using low-to-high individual bits."""
    r = pair.length
    bits = [(row >> j) % 2 for j in range(pair.budget)]
    stop = pair.addresses + pair.blocks
    payload = bits[stop:-1]
    majority = [sum(payload[i : i + r]) > r // 2 for i in range(0, len(payload), r)]
    out = bits[: pair.addresses]
    parity = sum(out) + bits[-1]
    for i, y in enumerate(bits[pair.addresses : stop]):
        group = out[i * 4 * r : (i + 1) * 4 * r]
        low, high, second, c = (sum(group[j : j + r]) > r // 2 for j in range(0, len(group), r))
        a = int(low) + 2 * high
        d = {a, (a + 1) % 4}
        if majority[i + 1]:
            if c:
                d = {(a + 1) % 4, (a + 1 + second) % 4}
            elif not second:
                d = {(a + 2) % 4}
        out.append(int(majority[i + 1] != y))
        out.extend(int(pos in d and y == 1) for pos in range(4))
        if arm == "A":
            parity += y if c else 0
        else:
            parity += 1 if c else 1 - y
    for label in range(2):
        out.extend(payload if label == bits[-1] else [int(majority[0])] * len(payload))
    out.append(parity % 2)
    check(len(out) == pair.width, "word width")
    return sum(bit << i for i, bit in enumerate(out))


def trace(pair: BankPair, row: int) -> tuple[int, int]:
    expected = []
    for arm in ("A", "B"):
        word = truth_word(pair, row, arm)
        actual = sum(pair.read(row, arm, j) << j for j in range(pair.width))
        check(actual == word, "simulator mismatch")
        expected.append(word)

    asked = set()

    def ask(j: int) -> int:
        check(0 <= j < pair.width and j not in asked, "illegal or repeated purchase")
        asked.add(j)
        return (expected[0] >> j) & 1

    check(pair.decode_a(ask) == row and len(asked) == pair.budget, "A lost a diagnosis")
    return tuple(expected)


def profiles(a: tuple[int, ...], b: tuple[int, ...], m: int, k: int) -> dict:
    last = 1 << (m - 1)
    check(len(a) == len(set(a)) == len(b) == len(set(b)), "duplicate complete response")
    check({x ^ y for x, y in zip(a, b, strict=True)} == {0, last}, "single test change")
    old = Counter(x & (last - 1) for x in a)
    check(max(old.values()) == 2, "no strict refinement")
    first = m + 1
    different = 0
    for mask in range(last, 1 << m):
        x = Counter(mask & row for row in a)
        y = Counter(mask & row for row in b)
        if x != y:
            first = min(first, mask.bit_count())
            different += 1
            check(mask.bit_count() > k, "labeled laws")
            check(sorted(x.values()) == sorted(y.values()), "fixed profiles")
    return {
        "rows": len(a),
        "old_pairs": sum(value == 2 for value in old.values()),
        "all_subsets": 1 << m,
        "changed_laws": different,
        "first_changed_law": first,
    }


def tiny(oracle: bool) -> dict:
    pair = BankPair(1, 1)
    a, b = zip(*(trace(pair, i) for i in range(1 << pair.budget)))
    data = profiles(a, b, pair.width, 4)
    if oracle:
        from probefork import Oracle

        for arm in ("A", "B"):
            obj = Oracle(pair.table(arm))
            found = obj.value(pair.budget).solved
            check(found == 1 << pair.budget, "tiny instance was expected to admit both trees")
            data["solved_" + arm] = found
    return data


def local(r: int) -> dict:
    """All 32 subsets of the five local tests and cancellation for every missing bit."""
    obj = BankPair(1, r)
    rows = []
    for addr in range(1 << (4 * r)):
        rows.append([])
        for z, y in product((0, 1), repeat=2):
            # Fill the second stored bank string uniformly with z. Disable the selector bit.
            row = addr | y << obj.addresses | (((1 << r) - 1) * z << (obj.addresses + 1 + r))
            x, yword = (truth_word(obj, row, arm) for arm in ("A", "B"))
            key = (x >> obj.addresses) % 32
            rows[-1].append(
                (z, y, key, (-1) ** (x >> (obj.width - 1)), (-1) ** (yword >> (obj.width - 1)))
            )
    for addr, batch in enumerate(rows):
        for k in range(4 * r):
            other = rows[addr ^ (1 << k)]
            for (z, y, resp, f, g), (zz, yy, resp2, f2, g2) in zip(batch, other, strict=True):
                check((z, y) == (zz, yy), "local row ordering")
                if y:
                    check(f == g, "unexpected change at y=1")
                else:
                    check(resp == resp2 and f - g + f2 - g2 == 0, "missing-bit sign cancellation")
    for mask in range(32):
        a = Counter()
        b = Counter()
        for batch in rows:
            cells = defaultdict(lambda: [0] * 6)
            for z, _, resp, f, g in batch:
                arr = cells[resp & mask]
                arr[z] += 1
                arr[2 + z] += f
                arr[4 + z] += g
            for u, v, p, q, s, t in cells.values():
                a[(u, v, min((p, q), (-p, -q)))] += 1
                b[(u, v, min((s, t), (-s, -t)))] += 1
        check(a == b, "joint signed count vectors")
    return {"length": r, "addresses": len(rows), "tested_masks": 32}


def bank(r: int) -> dict:
    """Check all distinct pairs of bit positions against each prescribed majority."""
    q = Fraction(comb(r - 1, (r - 1) // 2), 2 ** (r - 1))
    check(r * q * q <= 1, "central coefficient bound")
    vals = tuple(range(1 << r))
    for majority in range(2):
        supported = [x for x in vals if int(x.bit_count() > r // 2) == majority]
        for i in range(r):
            sign = sum(1 if (x >> i) & 1 else -1 for x in supported)
            check(Fraction(sign, len(supported)) == (2 * majority - 1) * q, "one bit bias")
            for j in range(i):
                counts = Counter(((x >> i) & 1, (x >> j) & 1) for x in supported)
                upper = Fraction(max(counts.values()), len(supported))
                check(4 * upper <= 1 + 2 * q, "two bit likelihood")
                check(2 * (counts[(0, 0)] + counts[(1, 1)]) == len(supported), "signed product")
    return {"length": r, "q": str(q), "words": len(vals)}


def precision(blocks: int, scale: int) -> dict:
    pair = BankPair(blocks, (scale + 1) ** 2)
    b = bound(pair)
    # Round upwards to nine decimal places, retaining the guarantee.
    parts = 10**9
    rounded = (b.numerator * parts + b.denominator - 1) // b.denominator
    return {
        "blocks": pair.blocks,
        "length": pair.length,
        "log2_rows": pair.budget,
        "labeled_order": 4 * pair.length,
        "tests": pair.width,
        "upper_parts_per_billion": rounded,
    }


def audit(oracle: bool = False) -> dict:
    rng = Random(39633)
    counts = []
    for blocks, length in ((2, 3), (4, 5), (6, 13)):
        pair = BankPair(blocks, length)
        values = [0, (1 << pair.budget) - 1]
        values.extend(rng.getrandbits(pair.budget) for _ in range(64))
        for row in values:
            trace(pair, row)
        counts.append({"blocks": blocks, "length": length, "rows": len(values)})
    return {
        "tiny": tiny(oracle),
        "local": [local(r) for r in (1, 3)],
        "bank": [bank(r) for r in (3, 5, 7, 9, 11)],
        "decode": counts,
        "bounds": [precision(64, 10**6), precision(128, 10**7), precision(256, 10**10)],
    }
