"""On-demand rows for an explicit pair approaching the first-deadline bound.

All integer fields are little endian. A proposal index is retained exactly
when it denotes a genuine row. Uniform rejection therefore samples names
with their correct frequency even among the rare profile corrections.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import comb, isqrt
from random import Random


@dataclass(frozen=True)
class Row:
    proposal: int
    kind: str
    a: int
    b: int
    p: int
    h: int
    e_left: int
    e_right: int
    group: int = -1
    markers: int = 0
    auxiliary: int = 0

    def label(self, arm: str) -> int:
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        return self.e_left if arm == "left" else self.e_right


def parity(x):
    return x.bit_count() & 1


def majorities(x, width, count):
    selector = (1 << width) - 1
    return sum(
        int(((x >> (t * width)) & selector).bit_count() > width // 2) << t for t in range(count)
    )


def bit_pattern(index, width):
    """The index-th binary digit of the integers from zero through width-1."""
    size = 1 << index
    block = ((1 << size) - 1) << size
    padded = ((width + 2 * size - 1) // (2 * size)) * 2 * size
    repeats = ((1 << padded) - 1) // ((1 << (2 * size)) - 1)
    return block * repeats & ((1 << width) - 1)


class Design:
    def __init__(self, prime: int):
        if (
            type(prime) is not int
            or prime < 3
            or prime % 2 == 0
            or any(prime % j == 0 for j in range(3, isqrt(prime) + 1, 2))
        ):
            raise ValueError("expected an odd prime")
        self.m = prime
        self.n = prime**3
        self._dimensions(prime**4, prime**4)

    def _dimensions(self, d, q):
        self.d, self.q, self.k = d, q, d + q
        self.r = 1 + (d + q - 2).bit_length()
        length = (q - 2) // self.r
        self.aux_width = length if length % 2 else length - 1
        if self.aux_width < 1:
            raise ValueError("not enough auxiliary bits")
        self.e = 2 * d + q + 1 + d * (q + 1)
        self.width = self.e + 1
        self.kinds = (1 << self.k, 6 << self.k, 1 << self.k, 16 << (d + self.r))
        self.proposals = sum(self.kinds)

    def label(self, mask):
        """Convert a majority vector to the membership bit and special coordinate."""
        sums = [
            sum(pow(t, power, self.m) for t in range(self.m) if (mask >> t) & 1) % self.m
            for power in range(1, 6)
        ]
        j = sum(value * self.m**i for i, value in enumerate(sums[:4]))
        return int(sums[4] < (self.m - 1) // 2), j

    def location(self, x):
        """Return membership in L and the zero-based special coordinate."""
        if not 0 <= x < 1 << self.d:
            raise ValueError("invalid address")
        flag, j = self.label(majorities(x, self.n, self.m))
        if flag:
            partner = self.label(majorities(x ^ (1 << j), self.n, self.m))
            return partner == (flag, j), j
        return False, j

    @cached_property
    def address_masses(self):
        """Count addresses in L and those of H separately at each special index."""
        per_mask = 1 << (self.d - self.m)
        pivotal = comb(self.n - 1, self.n // 2) << (self.d - self.m - self.n + 1)
        h = {}
        for mask in range(1 << self.m):
            flag, j = self.label(mask)
            # A pivotal flip changes the first residue except in block zero.
            count = (pivotal if j >= self.n else 0) if flag else per_mask
            if count:
                h[j] = h.get(j, 0) + count
        return (1 << self.d) - sum(h.values()), h

    @cached_property
    def basis(self):
        width = self.d + self.q - 1
        return ((1 << width) - 1, *(bit_pattern(i, width) for i in range(self.r - 1)))

    def signal(self, key):
        if type(key) is not int or not 0 <= key < 1 << self.r:
            raise ValueError("invalid majority key")
        word = 0
        for i, basis in enumerate(self.basis):
            if key >> i & 1:
                word ^= basis
        return word & ((1 << self.d) - 1), word >> self.d

    @cached_property
    def signals(self):
        return tuple(self.signal(s) for s in range(1 << self.r))

    @cached_property
    def prefixes(self):
        return frozenset(c for _, c in self.signals)

    @cached_property
    def signal_set(self):
        return frozenset(self.signals)

    def row(self, proposal: int) -> Row | None:
        """Decode one proposed name. None denotes an unoccupied address."""
        if type(proposal) is not int or not 0 <= proposal < self.proposals:
            raise ValueError("proposal out of range")
        d, q = self.d, self.q
        index = proposal
        for kind, span in zip("PDRM", self.kinds, strict=True):
            if index < span:
                break
            index -= span
        bits, x = divmod(index, 1 << d)
        if kind == "P":
            e = parity(x) ^ parity(bits)
            return Row(proposal, kind, x, x, bits, 0, e ^ 1, e)
        edge, j = self.location(x)
        if kind == "D":
            tag, p = divmod(bits, 1 << q)
            line, e = divmod(tag, 2)
            c = (x >> j) & 1
            f = parity(x) ^ c ^ parity(p)
            original = f == (c if line == 2 else 0)
            if not edge or (not original and (p & ((1 << (q - 1)) - 1)) not in self.prefixes):
                return None
            b = x if line == 0 else x ^ (1 << j)
            return Row(proposal, "D" if original else "V", x, b, p, int(line != 1), e, e ^ 1)
        if edge:
            return None
        if kind == "R":
            label, y = divmod(bits, 1 << (q - 2))
            i, v = divmod(label, 2)
            key = majorities(y, self.aux_width, self.r)
            z, c = self.signal(key)
            a, b = (x, z) if not i else (z, x)
            return Row(proposal, kind, a, b, c | (v << (q - 1)), 0, i, i, j, 7, y)
        # Two marker sites per distinct (a,b,p,group), each with both e values.
        tag, s = divmod(bits, 1 << self.r)
        z, c = self.signal(s)
        i, v, unchanged, e = (tag >> bit & 1 for bit in range(4))
        if i and self.location(z) == (False, j) and (x, c) in self.signal_set:
            return None  # Orientation zero already owns this tuple.
        a, b = (x, z) if not i else (z, x)
        return Row(
            proposal,
            kind,
            a,
            b,
            c | (v << (q - 1)),
            0,
            e,
            e ^ (1 - unchanged),
            j,
            3 if unchanged else 1,
        )

    def sample(self, rng: Random) -> Row:
        while True:
            item = self.row(rng.randrange(self.proposals))
            if item is not None:
                return item

    def read(self, row, arm, j):
        """One test result. The two menus share all columns but the final one."""
        if type(j) is not int or not 0 <= j < self.width:
            raise ValueError("unknown test")
        e = row.label(arm)
        if j == self.e:
            return e
        if j < self.d:
            return row.a >> j & 1
        if j < 2 * self.d:
            return row.b >> (j - self.d) & 1
        if j < 2 * self.d + self.q:
            return row.p >> (j - 2 * self.d) & 1
        j -= 2 * self.d + self.q
        if j == 0:
            return row.h
        group, bit = divmod(j - 1, self.q + 1)
        if group != row.group:
            return 0
        if bit < 3:
            return row.markers >> bit & 1
        return row.auxiliary >> (bit - 3) & 1

    def choices(self):
        """Yield the constructive policy. Send back only the purchased bit."""
        i = yield self.e
        x = 0
        for bit in range(self.d):
            x |= (yield self.d * i + bit) << bit
        edge, j = self.location(x)
        offset = 2 * self.d + self.q + 1 + j * (self.q + 1)
        group = False if edge else (yield offset)
        for bit in range(self.q - 1):
            if group and bit == self.q - 2:
                yield 2 * self.d + self.q - 1  # v
            else:
                yield (offset + 3 if group else 2 * self.d) + bit
        if edge:
            yield 2 * self.d + self.q - 1

    def trace(self, row, arm):
        controller = self.choices()
        j = next(controller)
        actions = []
        while True:
            bit = self.read(row, arm, j)
            actions.append((j, bit))
            try:
                j = controller.send(bit)
            except StopIteration:
                if len(actions) != self.k + 1 or len(dict(actions)) != self.k + 1:
                    raise ArithmeticError("invalid strategy path")
                return tuple(actions)

    @cached_property
    def overlaps(self):
        """Count possible source words with a given prefix and special coordinate."""
        groups = {}
        for z, c in self.signals:
            edge, j = self.location(z)
            if not edge:
                groups[c, j] = groups.get((c, j), 0) + 1
        return groups

    def terminal(self, arm, history):
        """Exact survivor count for a complete prescribed path (including zero)."""
        if arm not in ("left", "right") or len(history) != self.k + 1:
            raise ValueError("wrong arm or path length")
        gen = self.choices()
        expected = next(gen)
        for t, (a, b) in enumerate(history):
            if type(a) is not int or a != expected or type(b) is not int or b not in (0, 1):
                raise ValueError("off-policy history")
            try:
                expected = gen.send(b)
            except StopIteration:
                if t != self.k:
                    raise ValueError("short tree")
        i = history[0][1]
        x = sum(b << t for t, (_, b) in enumerate(history[1 : self.d + 1]))
        tail = history[self.d + 1 :]
        edge, j = self.location(x)
        _, masses = self.address_masses
        num_h = sum(masses.values())
        if edge:
            p = sum(b << t for t, (_, b) in enumerate(tail))
            prefix = p & ((1 << (self.q - 1)) - 1)
            c = (x >> j) & 1
            f = parity(p) ^ parity(x) ^ c
            count = int((parity(p) ^ parity(x) ^ int(arm == "left")) == i)
            if prefix in self.prefixes:
                count += 3  # Each D line has been closed under a v flip.
            else:
                count += 2 * int(f == 0) + int(f == (c ^ i))
            return count + 2 * num_h * int((x, prefix) in self.signal_set)
        if not tail[0][1]:
            prefix = sum(b << t for t, (_, b) in enumerate(tail[1:]))
            # The e answer fixes the missing bit on the diagonal. Extra markers
            # can come only from an opposite orientation with a different group.
            return 1 + 4 * (num_h - masses[j]) * int((x, prefix) in self.signal_set)
        if any(b for _, b in tail[1:-1]):
            return 1  # Only the single R row can have a nonzero auxiliary word.
        count = 1 << self.r
        for z, prefix in self.signals:
            if z == x:
                count += masses[j] - self.overlaps.get((prefix, j), 0)
        return 1 + 2 * count

    def counts(self):
        """Population and success counts of this policy, without any optimality claim."""
        low, masses = self.address_masses
        high = sum(masses.values())
        if low + high != 1 << self.d or len(self.signal_set) != 1 << self.r:
            raise ArithmeticError("unexpected number of address classes or signal vectors")
        overlap = sum(x * x for x in self.overlaps.values())
        masks = sum(self.overlaps.values())
        u = 1 << (self.q - 1)
        population = {
            "P": 1 << self.k,
            "D": 6 * u * low,
            "R": 2 * u * high,
            "V": 6 * len(self.prefixes) * low,
            "M": 4 * (4 * high * (1 << self.r) - 2 * overlap),
        }
        both = 4 * high * (u - 1) - 2 * masks * int(len(masses) > 1)
        extra = 2 * low * (u - len(self.prefixes))
        return dict(
            d=self.d,
            q=self.q,
            order=self.k,
            width=self.width,
            budget=self.k + 1,
            label_keys=len(masses),
            special_addresses=low,
            prefixes=len(self.prefixes),
            common_pairs=overlap,
            rows_by_kind=population,
            rows=sum(population.values()),
            left_policy=both + extra,
            right_policy=both,
        )
