"""Finite checks of the construction with fixed identifying subsets.

The dimension and probability bounds use the parameters in named.md.
The reduced table uses a separate constant fallback as a unit test of
the local matching, guard logic and perfect strategy on non-guard rows.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import isqrt
from pathlib import Path
from random import Random

from .audit import check


@dataclass(frozen=True)
class Parameters:
    blocks: int
    prime: int

    def __post_init__(self):
        n, p = self.blocks, self.prime
        if type(n) is not int or n < 1:
            raise ValueError("need at least one block")
        if type(p) is not int or p < 64 * n or any(p % j == 0 for j in range(2, isqrt(p) + 1)):
            raise ValueError("use a prime of at least 64 times the number of blocks")
        check(self.bits < p**11, "polynomial degree")
        check(10 * (self.guesses - 1) < p, "private evaluation point")
        check(self.guesses <= self.length // 2, "residual majority size")

    @property
    def payload(self) -> int:
        return 4 * self.blocks.bit_length()

    @property
    def guesses(self) -> int:
        return 2 * self.blocks + 3

    @property
    def strings(self) -> int:
        return self.blocks + self.payload + self.prime**2

    @property
    def length(self) -> int:
        return self.prime**8

    @property
    def bits(self) -> int:
        return self.strings * self.length

    @property
    def addresses(self) -> int:
        return 4 * self.blocks * self.length

    @property
    def budget(self) -> int:
        return self.bits + self.addresses + self.blocks * (self.payload + 1) + 1

    @property
    def width(self) -> int:
        return (
            self.addresses
            + 5 * self.blocks
            + 2 * self.bits
            + 1
            + (self.blocks * self.payload << (self.payload + 1))
        )

    def guarantee(self) -> tuple[Fraction, Fraction]:
        """A lower bound and B upper bound. Use exact integers throughout."""
        n, r = self.blocks, self.payload
        rho = Fraction(1, self.prime**4)
        gamma = Fraction(n, 2**r)
        d = n // 32
        outside = (1 + 16 * n + 2 * self.strings) * rho + (r + 1) * gamma
        late = Fraction(4, 1 << d)
        early = Fraction(n + 2, 1 << r) + (1 + (3**d) * Fraction(11, 12) ** n) / 2
        eta = outside + late + (1 + 2 * rho) ** self.guesses * early
        return max(0, 1 - 2 * gamma), min(1, (2 * gamma + eta) / (1 - rho))

    def evaluation(self, index: int, a: int) -> int:
        p = self.prime
        if not 0 <= index < self.bits or not 0 <= a < p:
            raise ValueError("invalid bank position or field element")
        power = 1
        total = 0
        while index:
            index, digit = divmod(index, p)
            total = (total + power * digit) % p
            power = power * a % p
        return total

    def private_positions(self, indices: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        """An explicit independent pivot for each column in the given joint test."""
        if len(set(indices)) != len(indices) or not 1 <= len(indices) <= self.guesses:
            raise ValueError("expected distinct indices within Q")
        pending = set(indices)
        pivots = {}
        for a in range(self.prime):
            values = {j: self.evaluation(j, a) for j in indices}
            counts = Counter(values.values())
            for j in tuple(pending):
                if counts[values[j]] == 1:
                    pivots[j] = (a, values[j])
                    pending.remove(j)
            if not pending:
                break
        check(not pending, "jointly fair fallback bits")
        return tuple(pivots[j] for j in indices)


@dataclass(frozen=True)
class Mini:
    """One block, R=1, one-bit payload and index, two bank bits, fallback 00."""

    address: int
    y: int
    data: int
    payload: int
    copy: int

    def responses(self) -> tuple[int, int]:
        a = self.address % 4
        b = 1 + (self.address // 4) % 2
        c = self.address // 8
        u = self.data >> 2
        w = self.data % 4
        z = w % 2
        index = w // 2
        positions = [a, a + 1]
        if z and c:
            positions = [a + 1, a + b]
        if z and not c and b == 1:
            positions = [a + 2]
        old = self.address | ((self.y ^ z) << 4)
        if self.y and self.payload:
            for j in positions:
                old |= 1 << (5 + j % 4)
        old |= w << (9 + 2 * u)
        old |= self.payload << (13 + self.y + 2 * index)
        left = self.address.bit_count() % 2 ^ u ^ self.copy ^ (c * self.y)
        right = self.address.bit_count() % 2 ^ u ^ self.copy ^ 1 ^ ((1 - c) * self.y)
        return old | (left << 17), old | (right << 17)


def reduced_rows() -> tuple[Mini, ...]:
    return tuple(
        Mini(addr, y, w + 4 * u, payload, copy)
        for addr, y, w, u in product(range(16), range(2), range(1, 4), range(2))
        for payload, copy in ((1, 0), (0, 0), (0, 1))
    )


def decode_mini(ask) -> Mini:
    address = sum(ask(k) << k for k in range(4))
    c = address >> 3
    local = ask(5 + (address + 1) % 4 if c else 4)
    selector = ask(17) ^ (address.bit_count() % 2) ^ (c * local)
    w = sum(ask(9 + j + 2 * selector) << j for j in range(2))
    y = local if c else local ^ (w % 2)
    payload = ask(13 + 2 * (w // 2) + y)
    return Mini(address, y, w + 4 * selector, payload, 0)


def verify_decoding(rows: tuple[Mini, ...], a: tuple[int, ...]) -> int:
    decoded = 0
    for row, word in zip(rows, a, strict=True):
        if not row.payload:
            continue
        probes = set()

        def ask(index, probes=probes, word=word):
            check(index not in probes and 0 <= index < 18, "illegal query")
            probes.add(index)
            return (word >> index) & 1

        check(decode_mini(ask) == row, "strategy A")
        selected = sum(1 << j for j in probes)
        check(len(probes) == 9, "strategy budget")
        check(sum((x & selected) == (word & selected) for x in a) == 1, "uncertified row")
        decoded += 1
    return decoded


def columns(words: tuple[int, ...], width: int) -> tuple[int, ...]:
    return tuple(sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(width))


def traverse(a: tuple[int, ...], b: tuple[int, ...], width: int) -> dict:
    """All named fixed isolations and all indexed profiles, using exact row masks."""
    check(len(a) == len(set(a)) == len(b) == len(set(b)), "distinct complete rows")
    old = columns(a, width - 1)
    check(old == columns(b, width - 1), "multiple changes")
    left = columns(a, width)[-1]
    right = columns(b, width)[-1]
    check(left != right, "expected a genuine change")
    first = width + 1
    subsets = 0
    different = 0
    ordinary = 0

    def visit(cells, start, size):
        nonlocal first, subsets, different, ordinary
        subsets += 1
        unequal = False
        changes = []
        for cell in cells:
            x = cell & left
            y = cell & right
            if x == y:
                continue
            if x == cell ^ y:
                unequal |= x.bit_count() != y.bit_count()
                continue
            # In every mixed cell, even a single isolated row in just one side
            # would distinguish the sets of named successes.
            a0, a1, b0, b1 = map(int.bit_count, (x, cell ^ x, y, cell ^ y))
            check(min(a0, a1, b0, b1) > 1, "named isolation changed")
            unequal |= a0 != b0
            if (a0, a1) not in ((b0, b1), (b1, b0)):
                changes.extend(((a0, b0), (a1, b1)))
        if unequal:
            different += 1
            first = min(first, size + 1)
        if changes:
            ordinary += 1
            check(sorted(s for s, _ in changes) == sorted(t for _, t in changes), "profile")
        for j in range(start, len(old)):
            groups = []
            for cell in cells:
                hit = cell & old[j]
                if hit and hit != cell:
                    groups.extend((hit, cell ^ hit))
                else:
                    groups.append(cell)
            visit(groups, j + 1, size + 1)

    visit([(1 << len(a)) - 1], 0, 0)
    check(subsets == 1 << (width - 1), "ordinary inventory")
    check(first > 4, "labeled order")
    return {
        "fixed_subsets": subsets * 2,
        "matched_names_and_profiles": subsets * 2,
        "changed_laws": different,
        "first_changed_law": first,
        "needed_cell_permutation": ordinary,
    }


def reduced(oracle=False) -> dict:
    rows = reduced_rows()
    a, b = zip(*(row.responses() for row in rows))
    result = {
        "width": 18,
        "budget": 9,
        "rows": len(rows),
        "old_ties": sum(1 for row in rows if row.copy),
        "clean_certified_A": verify_decoding(rows, a),
        **traverse(a, b, 18),
    }
    if oracle:
        from probefork import Oracle, Table

        for label, words in (("A", a), ("B", b)):
            result["solved_" + label] = Oracle(Table(len(rows), columns(words, 18))).value(9).solved
    return result


def bounds() -> list[dict]:
    out = []
    for n, p in ((128, 8209), (512, 65537), (1024, 65537), (2048, 131101)):
        obj = Parameters(n, p)
        a, b = obj.guarantee()
        precision = 10**12
        out.append(
            {
                "blocks": n,
                "prime": p,
                "order": 4 * obj.length,
                "budget": obj.budget,
                "width": obj.width,
                "A_lower_parts_per_trillion": int(a * precision),
                "B_upper_parts_per_trillion": -int((-b * precision) // 1),
                "gap_lower_parts_per_trillion": int((a - b) * precision),
            }
        )
    return out


def pivots() -> list[dict]:
    out = []
    rng = Random(726839)
    for n, p in ((1, 67), (3, 193), (7, 449), (32, 2053)):
        obj = Parameters(n, p)
        # Include collisions at many points and genuinely degree-ten polynomials.
        group = tuple(j * p for j in range(obj.guesses))
        other = tuple(rng.randrange(obj.bits) for _ in range(obj.guesses - 1)) + (obj.bits - 1,)
        for indices in (group, other):
            chosen = obj.private_positions(indices)
            for x, (a, value) in zip(indices, chosen, strict=True):
                ys = []
                for y in indices:
                    digits = tuple((y // p**i) % p for i in range(11))
                    found = sum(d * a**i for i, d in enumerate(digits)) % p
                    if y == x:
                        check(value == found, "polynomial evaluation")
                    ys.append(found)
                check(ys.count(value) == 1, "pivot collision")
        out.append({"blocks": n, "prime": p, "positions_per_group": obj.guesses})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = {"bounds": bounds(), "pivots": pivots(), "mini": reduced(args.oracle)}
    if args.check:
        path = Path(__file__).with_name("named.json")
        stored = json.loads(path.read_text(encoding="utf-8"))
        if not args.oracle:
            for key in ("solved_A", "solved_B"):
                del stored["mini"][key]
        check(output == stored, "stored audit")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
