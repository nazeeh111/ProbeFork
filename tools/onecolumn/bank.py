"""An implicit single-column example and an exact-rational probability guarantee.

The candidate integer contains low to high bits: all 4RL address bits,
all L local bits y, (L+1)R bank bits starting at w0, and u. The public
test indices are address bits, five local tests per block, bank zero,
bank one and finally the one differing test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt


@dataclass(frozen=True)
class BankPair:
    """R=1 is included as a finite algebra check, not as a large-gap pair."""

    blocks: int
    length: int

    def __post_init__(self) -> None:
        if type(self.blocks) is not int or self.blocks <= 0:
            raise ValueError("the number of blocks must be a positive integer")
        if type(self.length) is not int or self.length <= 0 or self.length % 2 == 0:
            raise ValueError("use an odd positive string length")

    @property
    def addresses(self) -> int:
        return 4 * self.blocks * self.length

    @property
    def bank_bits(self) -> int:
        return (self.blocks + 1) * self.length

    @property
    def budget(self) -> int:
        """Number of bits in a row label, also the cost of the perfect A tree."""
        return self.addresses + self.blocks + self.bank_bits + 1

    @property
    def width(self) -> int:
        return self.addresses + 5 * self.blocks + 2 * self.bank_bits + 1

    def _majority(self, bits: int, index: int) -> int:
        string = (bits >> (index * self.length)) & ((1 << self.length) - 1)
        return int(string.bit_count() * 2 > self.length)

    def _context(self, row: int, block: int) -> tuple[int, int, int, int]:
        pos = block * 4 * self.length
        raw = (row >> pos) & ((1 << (4 * self.length)) - 1)
        x, y, z, c = (self._majority(raw, j) for j in range(4))
        return x + 2 * y, 1 + z, c, raw.bit_count() % 2

    def _upgrade(self, row: int, arm: str) -> int:
        e = row >> (self.budget - 1)
        for block in range(self.blocks):
            _, _, c, h = self._context(row, block)
            y = (row >> (self.addresses + block)) & 1
            e ^= h ^ ((c & y) if arm == "A" else 1 ^ ((1 - c) & y))
        return e

    def read(self, row: int, arm: str, index: int) -> int:
        """A single test on a row of either complete table."""
        if type(row) is not int or row < 0 or row.bit_length() > self.budget:
            raise ValueError("row is outside the library")
        if arm not in ("A", "B"):
            raise ValueError("select arm A or B")
        if type(index) is not int or not 0 <= index < self.width:
            raise ValueError("invalid test number")
        if index < self.addresses:
            return (row >> index) & 1
        if index == self.width - 1:
            return self._upgrade(row, arm)
        offset = index - self.addresses
        data = row >> (self.addresses + self.blocks)
        local_end = 5 * self.blocks
        if offset >= local_end:
            label, bit = divmod(offset - local_end, self.bank_bits)
            return (data >> bit) & 1 if data >> self.bank_bits == label else self._majority(data, 0)
        block, slot = divmod(offset, 5)
        y = (row >> (self.addresses + block)) & 1
        z = self._majority(data, block + 1)
        if slot == 0:
            return y ^ z
        if not y:
            return 0
        a, length, c, _ = self._context(row, block)
        relative = (slot - 1 - a) % 4
        if not z:
            return int(relative <= 1)
        if c:
            return int(1 <= relative <= length)
        return int(relative == 2 if length == 1 else relative <= 1)

    def decode_a(self, ask: Callable[[int], int]) -> int:
        """Use the public A strategy with access only to the specified readings."""
        result = sum(ask(i) << i for i in range(self.addresses))
        label = ask(self.width - 1)
        pending: list[tuple[int, int]] = []
        for block in range(self.blocks):
            a, _, c, h = self._context(result, block)
            first = self.addresses + 5 * block
            label ^= h
            if c:
                y = ask(first + 1 + (a + 1) % 4)
                label ^= y
                result |= y << (self.addresses + block)
            else:
                pending.append((block, ask(first)))
        first = self.addresses + 5 * self.blocks + label * self.bank_bits
        data = sum(ask(first + j) << j for j in range(self.bank_bits))
        for block, bit in pending:
            result |= (bit ^ self._majority(data, block + 1)) << (self.addresses + block)
        return result | ((data | label << self.bank_bits) << (self.addresses + self.blocks))

    def table(self, arm: str):
        """Materialize a tiny instance for the standard ProbeFork API."""
        from probefork import Table

        if self.budget > 12:
            raise ValueError("use read() directly for larger instances")
        count = 1 << self.budget
        return Table(
            count,
            tuple(
                sum(self.read(row, arm, j) << row for row in range(count))
                for j in range(self.width)
            ),
        )


def bound(pair: BankPair) -> Fraction:
    """Upper bound on optimal B success. No table or large string is allocated."""
    q = Fraction(1, isqrt(pair.length))
    bad = (18 * pair.blocks + 2) * q
    comparison = Fraction(1, 2) + Fraction(3, 2) * Fraction(11, 12) ** pair.blocks
    return min(Fraction(1), bad + (1 + q) ** 2 * comparison)
