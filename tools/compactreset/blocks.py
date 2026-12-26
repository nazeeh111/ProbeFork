"""Construct ordinary response words for a short menu with many distinct paths.

An address is a sequence of desired binary answers ending in one. In a common
block, the preceding answer vector selects the *set* of tests. A target keeps
the address on its path. A blocker differs on just one of those tests. The
unqueried answers are also fixed before the experiment, including after a flip.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

from .linear import require


def fill(selected, alternatives, desired):
    """Assign off-path bits by conditional expectations, one block at a time.

    Each clause is a partial assignment that would let one wrong subset recover
    the desired vector. Keep the expected number of such collisions below one.
    """
    out = dict(zip(selected, desired, strict=True))
    clauses = []
    for subset in alternatives:
        wanted = dict(zip(subset, desired, strict=True))
        if all(wanted[t] == out[t] for t in wanted.keys() & out.keys()):
            clauses.append({t: v for t, v in wanted.items() if t not in out})
    scale = len(desired)
    require(sum(1 << (scale-len(row)) for row in clauses) < 1 << scale,
            "no strict first-moment bound")
    while clauses:
        require(all(clauses), "forced collision")
        test = min(clauses[0])
        costs = [0, 0]
        for row in clauses:
            if test in row:
                costs[row[test]] += 1 << (scale-len(row))
        bit = int(costs[1] < costs[0])
        out[test] = bit
        clauses = [row for row in clauses if row.pop(test, bit) == bit]
    return out


def subset_family(k, alphabet):
    """Small explicit examples. Every pair shares at most one coordinate.

    The alphabet is a prime of size at least k. A word selects one test per
    position using the values of an affine function there. Pairwise overlap
    is also checked directly. At k=2 we use four disjoint subsets.
    """
    require(k >= 2 and alphabet >= k and alphabet**2 >= 1 << k, "insufficient labels")
    code = {}
    for i, address in enumerate(product(range(2), repeat=k)):
        a, b = divmod(i, alphabet)
        code[address] = tuple(t*alphabet+(a*t+b) % alphabet for t in range(k))
    return code


def flipped(bits):
    for i, bit in enumerate(bits):
        yield (*bits[:i], 1-bit, *bits[i+1:])


@dataclass(frozen=True)
class Word:
    bits: int
    path: tuple[int, ...]


class Menu:
    """Unroll a specified finite block experiment. Test IDs are zero-based."""

    def __init__(self, depth, spare, k, code):
        require(depth >= 1 and 0 <= spare < depth and k > 0, "dimensions")
        self.depth, self.spare, self.k = depth, spare, k
        blocks = (depth-k*(spare+1)-spare)//k
        require(blocks >= 1, "no first block")
        self.prefix = k*blocks
        require(set(code) == set(product(range(2), repeat=k)), "incomplete code")
        require(all(len(xs) == k and tuple(sorted(set(xs))) == xs and min(xs) >= 0
                    for xs in code.values()), "subset layout")
        # Renumber only indices which are actually used by the family.
        numbers = {v: i for i, v in enumerate(sorted(set().union(*code.values())))}
        self.code = {a: tuple(numbers[x] for x in row) for a, row in code.items()}
        self.pool = len(numbers)
        self.separation = min(len(set(a)-set(b)) for a, b in combinations(code.values(), 2))
        if blocks > 1:
            # Only the prefix positions in earlier blocks can have flipped.
            require(self.separation > spare and 1 << self.separation > self.prefix-k,
                    "overlapping subsets do not guarantee separation")
        offset = k+(blocks-1)*self.pool
        self.private = {}
        for j in range(spare+1):
            for t in range(depth-j-self.prefix):
                width = 2 << min(j+1, t)
                self.private[depth-j, t] = range(offset, offset+width)
                offset += width
        self.width = offset

    def _common(self, start, vector):
        return tuple(self.k+(start//self.k-1)*self.pool+i for i in self.code[vector])

    def _tail(self, d, t, vector, past):
        index = vector[t % self.k]
        for bit in past[max(0, t-(self.depth-d+1)):t]:
            index = 2*index+bit
        return self.private[d, t][index]

    def target(self, address):
        d, k = len(address), self.k
        require((d, 0) in self.private and set(address) <= {0, 1} and address[-1] == 1,
                "invalid address")
        base = tuple(address[:k])
        word = {i: value for i, value in enumerate(base)}
        path = list(range(k))
        wrong = set(flipped(base))
        for start in range(k, self.prefix, k):
            right = self._common(start, base)
            others = [self._common(start, bits) for bits in sorted(wrong)]
            base = tuple(address[start:start+k])
            setting = fill(right, others, base)
            word.update(setting)
            path.extend(right)
            wrong = {tuple(setting.get(i, 0) for i in row) for row in others}
            wrong.update(flipped(base))
            require(base not in wrong, "a single flip recovered the target")
        tail = address[self.prefix:]
        for t, bit in enumerate(tail):
            selected = self._tail(d, t, base, tail)
            path.append(selected)
            for index in self.private[d, t]:
                word[index] = bit ^ int(index != selected)
        return Word(sum(value << i for i, value in word.items()), tuple(path))

    def walk(self, d, bits):
        """Traverse from measured bits alone, without a target or its path."""
        require((d, 0) in self.private and 0 <= bits < 1 << self.width, "instrument")
        path = list(range(self.k))
        vector = tuple((bits >> i) & 1 for i in path)
        for start in range(self.k, self.prefix, self.k):
            block = self._common(start, vector)
            path.extend(block)
            vector = tuple((bits >> i) & 1 for i in block)
        answers = []
        for t in range(d-self.prefix):
            index = self._tail(d, t, vector, answers)
            path.append(index)
            answers.append((bits >> index) & 1)
        return tuple(path), answers[-1]
