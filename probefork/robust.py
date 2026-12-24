"""A sensitivity analysis with at most one wrong measurement in a fixed menu.

The target is the noiseless full response class. Each measurement can be
bought once. An error, if present, is attached to one probe before the episode.
The support and impossibility certificates are distribution free within this
model. The planner optimizes probability of a *sound* certificate under an
explicit prior on the position of the error, not worst-case probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations

from .core import History, Table, _measurements, indices
from .oracle import Value


@dataclass(frozen=True)
class Evidence:
    """Rows at zero and one disagreement, plus the mask of unasked tests."""

    zero: int
    one: int
    unasked: int

    @property
    def possible(self):
        return self.zero | self.one


@dataclass(frozen=True)
class Collision:
    """Two incompatible classes and a common completion of all remaining bits."""

    a: int
    b: int
    word: tuple[int, ...]


def advance(state: Evidence, agree: int, probe: int) -> Evidence:
    """One update. 'agree' is the bitset of rows predicting the observed outcome."""
    return Evidence(
        state.zero & agree,
        (state.one & agree) | (state.zero & ~agree),
        state.unasked & ~(1 << probe),
    )


def support(table: Table, history: History) -> Evidence:
    """The two compatible sets stay disjoint. Rows with two mismatches drop out."""
    state = Evidence(table.full, 0, (1 << table.m) - 1)
    for j, bit in _measurements(history, table.m):
        col = table.columns[j]
        state = advance(state, col if bit else table.full ^ col, j)
    if not state.possible:
        raise ValueError("inconsistent even with one error")
    return state


def collision(table: Table, history: History = ()) -> Collision | None:
    """Return a witness that guaranteed recovery is impossible, even at full budget.

    A collision means *some* future outcomes can maintain both explanations.
    Other future outcomes may still resolve the class.
    """
    # A witness includes previously observed bits, even from a one-shot iterator.
    history = tuple(_measurements(history, table.m))
    state = support(table, history)
    words = table.rows()
    for i, j in combinations(indices(state.possible), 2):
        a, b = words[i], words[j]
        if a == b:
            continue
        differ = [k for k in indices(state.unasked) if a[k] != b[k]]
        ri, rj = (int(state.zero >> h & 1) for h in (i, j))
        if len(differ) <= ri + rj:
            common = list(a)
            for k, bit in history:
                common[k] = bit
            for k in differ[:ri]:
                common[k] = b[k]
            return Collision(i, j, tuple(common))
    return None


def check_collision(table: Table, history: History, proof: Collision) -> bool:
    """Verify the proposed completion by direct comparison to both full words."""
    try:
        if type(proof) is not Collision or type(proof.word) is not tuple:
            return False
        if len(proof.word) != table.m or any(
            type(x) is not int or x not in (0, 1) for x in proof.word
        ):
            return False
        if any(type(i) is not int or not 0 <= i < table.n for i in (proof.a, proof.b)):
            return False
        for j, y in _measurements(history, table.m):
            if proof.word[j] != y:
                return False
        a, b = (tuple(table.read(i, j) for j in range(table.m)) for i in (proof.a, proof.b))
        return a != b and all(
            sum(x != z for x, z in zip(word, proof.word, strict=True)) <= 1 for word in (a, b)
        )
    except (TypeError, ValueError):
        return False


class ErrorOracle:
    """Exact finite-horizon policy with one possible faulty bit.

    Each row is uniform. No corruption has weight clean, a flip at each
    individual column has weight one. By default the chance of any error
    is 1/10, including errors on columns the policy never purchases.
    """

    def __init__(self, table: Table, clean: int | None = None):
        self.table = table
        self.clean = max(1, 9 * table.m) if clean is None else clean
        if type(self.clean) is not int or self.clean <= 0:
            raise ValueError("a positive integer clean weight is required")
        self.total = table.n * (table.m + self.clean)
        self._block = [0] * table.n
        for block in table.blocks:
            for i in indices(block):
                self._block[i] = block
        self._best = cache(self._solve)

    def mass(self, state: Evidence) -> int:
        """Together the two child masses always equal the parent mass."""
        return (
            self.clean + state.unasked.bit_count()
        ) * state.zero.bit_count() + state.one.bit_count()

    def resolved(self, state: Evidence) -> bool:
        s = state.possible
        return bool(s) and s & ~self._block[(s & -s).bit_length() - 1] == 0

    def _solve(self, s, remaining):
        weight = self.mass(s)
        if self.resolved(s):
            return Value(weight, 0), None
        best, choice = Value(0, 0), None
        if remaining:
            for j in indices(s.unasked):
                c = self.table.columns[j]
                pos = advance(s, c, j)
                neg = advance(s, self.table.full ^ c, j)
                if not pos.possible or not neg.possible:
                    continue
                x = self._best(pos, remaining - 1)[0]
                y = self._best(neg, remaining - 1)[0]
                v = Value(x.solved + y.solved, x.neg_cost + y.neg_cost - weight)
                if v > best:
                    best, choice = v, j
        return best, choice

    def _start(self, remaining: int, history: History) -> Evidence:
        if type(remaining) is not int or remaining < 0:
            raise ValueError("bad budget")
        return support(self.table, history)

    def solve(self, remaining: int, history: History = ()) -> tuple[Value, int | None]:
        """Return the pair of unnormalized counts and the chosen next test, or stop."""
        return self._best(self._start(remaining, history), remaining)

    def probability(self, remaining: int, history: History = ()) -> Fraction:
        """Use the same conditional evidence for numerator and denominator."""
        state = self._start(remaining, history)
        value, _ = self._best(state, remaining)
        return Fraction(value.solved, self.mass(state))

    def expanded(self) -> tuple[Table, tuple[int, ...]]:
        """Independent finite reduction for auditing with the standard exact oracle.

        Build an explicit list of equally likely (row, error) worlds. The target
        groups all worlds with the same underlying clean signature, including
        worlds which disagree on the observed measurements.
        """
        width = self.table.m + self.clean
        words = []
        for row in self.table.rows():
            words.extend([row] * self.clean)
            for j in range(self.table.m):
                words.append((*row[:j], 1 - row[j], *row[j + 1 :]))
        columns = tuple(
            sum(word[j] << i for i, word in enumerate(words)) for j in range(self.table.m)
        )
        mask = (1 << width) - 1
        groups = tuple(sum(mask << (width * i) for i in indices(b)) for b in self.table.blocks)
        return Table(len(words), columns), groups
