"""Independent devices under a single hard cap on total measurements.

Each purchase reads one test of one device. A complete local tree stops
the first time the signature class is known. Full-tree laws, deadline
bounds and small exact shared-budget problems use integer arithmetic.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import groupby
from math import prod

from .core import History, Panel, Report, Result, Table, _index, prove, verify


def _dimensions(copies, budget):
    if type(copies) is not int or copies < 1:
        raise ValueError("expected at least one device")
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid total budget")


@dataclass(frozen=True)
class DepthLaw:
    """Number of equally weighted rows completing after 0, 1, ... purchases."""

    counts: tuple[int, ...]

    def __post_init__(self):
        if (
            type(self.counts) is not tuple
            or not self.counts
            or not self.counts[-1]
            or any(type(i) is not int or i < 0 for i in self.counts)
        ):
            raise ValueError("expected a nonempty depth histogram without trailing zeros")

    @property
    def mean(self) -> Fraction:
        return Fraction(sum(i * c for i, c in enumerate(self.counts)), sum(self.counts))

    @property
    def variance(self) -> Fraction:
        second = sum(i * i * c for i, c in enumerate(self.counts))
        return Fraction(second, sum(self.counts)) - self.mean**2

    def moment(self, z: Fraction) -> Fraction:
        if type(z) not in (int, Fraction) or z <= 0:
            raise ValueError("expected a positive rational")
        total = 0
        for c in reversed(self.counts):
            total = total * z + c
        return Fraction(total, sum(self.counts))

    def through(self, copies: int, budget: int) -> Fraction:
        """Exact CDF of total depth for independent use of this same tree.

        If C = A**copies, then A C' = copies A' C. Remove the known minimum
        cost, then stream coefficients of C through the requested cutoff.
        Only degree(A) previous coefficients are needed.
        """
        _dimensions(copies, budget)
        first = next(i for i, c in enumerate(self.counts) if c)
        a = self.counts[first:]
        end = budget - first * copies
        if end < 0:
            return Fraction(0)
        if end >= (len(a) - 1) * copies:
            return Fraction(1)
        total = a[0] ** copies
        recent = [total]
        for k in range(1, end + 1):
            num = sum(
                ((copies + 1) * j - k) * a[j] * recent[-j] for j in range(1, min(len(a), k + 1))
            )
            coeff, rem = divmod(num, k * a[0])
            if rem or coeff < 0:
                raise ArithmeticError("invalid generating polynomial")
            total += coeff
            recent.append(coeff)
            if len(recent) >= len(a):
                recent.pop(0)
        return Fraction(total, sum(a) ** copies)


def _join(a, b):
    counts = [0] * (max(len(a.counts), len(b.counts)) + 1)
    for child in (a, b):
        for i, c in enumerate(child.counts):
            counts[i + 1] += c
    return DepthLaw(tuple(counts))


class Completion:
    """Shortest mean completion tree or best exponentially weighted tree.

    With z=1, minimize mean depth, then prefer low or high variance.
    For 0<z<1 maximize E[z**D]. For z>1 minimize it. Extremes are taken
    over trees which always certify, regardless of their maximum depth.
    """

    def __init__(self, table: Table, z: Fraction = Fraction(1), *, variance="low"):
        if type(z) not in (int, Fraction) or z <= 0:
            raise ValueError("use a positive rational weight")
        if variance not in ("low", "high"):
            raise ValueError("variance must be low or high")
        self.table, self.z, self.variance = table, Fraction(z), variance
        self._best = cache(self._solve)

    def _solve(self, live: int):
        choices = []
        for j in self.table.splitters(live):
            left = live & ~self.table.columns[j]
            law = _join(self._best(left)[0], self._best(live ^ left)[0])
            cost = 0 if self.z == 1 else law.moment(self.z)
            key = (
                -cost if self.z < 1 else cost,
                law.mean,
                law.variance if self.variance == "low" else -law.variance,
                j,
            )
            choices.append((key, law, j))
        if not choices:
            return DepthLaw((live.bit_count(),)), None
        _, law, j = min(choices)
        return law, j

    def _state(self, live):
        if type(live) is not int or not 0 < live <= self.table.full:
            raise ValueError("invalid live set")
        return self._best(live)

    def choose(self, live: int) -> int | None:
        """Next informative test, or None if the signature class is known."""
        return self._state(live)[1]

    @property
    def law(self) -> DepthLaw:
        return self._best(self.table.full)[0]

    def bounds(self, copies: int, budget: int) -> tuple[Fraction, Fraction]:
        """Attainable repeated-tree success and upper bound for any interleaving.

        At z >= 1 the upper bound is trivial. At z < 1, extending any
        strategy to full resolution and applying Markov's inequality to
        z**D bounds its probability of meeting the deadline.
        """
        lower = self.law.through(copies, budget)
        if self.z >= 1:
            return lower, Fraction(1)
        upper = self.law.moment(self.z) ** copies / self.z**budget
        return lower, min(upper, Fraction(1))


@dataclass(frozen=True)
class PooledObservation:
    table: Table
    histories: tuple[History, ...]
    remaining: int

    @property
    def live(self) -> tuple[int, ...]:
        return tuple(self.table.survivors(h) for h in self.histories)

    def reports(self) -> tuple[Report, ...]:
        """Exact factorized report for all devices, including unresolved ones."""
        return tuple(prove(self.table, h) for h in self.histories)


class PooledEpisode:
    """One executable panel with independent, privately supplied copies.

    A tuple of exact local reports describes the Cartesian surviving set
    without materializing it. The whole set must be conclusive to score +1.
    """

    def __init__(self, panel: Panel, rows: tuple[int, ...], budget: int):
        self._rows = tuple(rows)
        _dimensions(len(self._rows), budget)
        self._table, self._panel = panel.compile(), panel
        if any(not _index(row, self._table.n) for row in self._rows):
            raise ValueError("truth outside library")
        self._budget, self._spent = budget, 0
        self._histories: list[History] = [()] * len(self._rows)
        self._done = False

    def observe(self) -> PooledObservation:
        return PooledObservation(
            Table(self._table.n, self._table.columns),
            tuple(self._histories),
            self._budget - self._spent,
        )

    def measure(self, device: int, test: int) -> PooledObservation:
        if self._done:
            raise RuntimeError("episode already submitted")
        if (
            not _index(device, len(self._rows))
            or not _index(test, self._table.m)
            or self._spent >= self._budget
            or any(j == test for j, _ in self._histories[device])
        ):
            raise ValueError("measurement unavailable")
        row = self._rows[device]
        bit = self._panel.read(row, test)
        if bit != self._table.read(row, test):
            raise RuntimeError("simulator and compiled response disagree")
        self._histories[device] += ((test, bit),)
        self._spent += 1
        return self.observe()

    def submit(self, reports: tuple[Report, ...]) -> Result:
        if self._done:
            raise RuntimeError("episode already submitted")
        self._done = True
        if type(reports) is not tuple or len(reports) != len(self._rows):
            return Result(False, -1, self._spent, False)
        valid, conclusive, unsupported = True, True, False
        for report, h in zip(reports, self._histories, strict=True):
            ok = verify(self._table, h, report, budget=self._budget)
            claimed = (
                type(report) is Report
                and type(report.verdict) is str
                and report.verdict in ("identified", "ambiguous")
            )
            valid &= ok
            conclusive &= claimed
            unsupported |= claimed and not ok
        return Result(valid, int(conclusive) if valid else -1, self._spent, unsupported)


@dataclass(frozen=True)
class _Game:
    """Equivalent continuations, retaining the number of rows behind each move."""

    size: int
    moves: tuple[tuple[int, int], ...]
    earliest: int
    guarantee: int
    safe_move: tuple[int, int] | None
    unique_law: DepthLaw | None


class PooledOracle:
    """Exact all-device policy with a common deadline.

    The state is a multiset of unresolved local decision problems, or an
    ordered list when serial=True. Serial testing finishes each device
    before starting the next one. In either version, local states
    with the same size and the same possible unordered child pairs are
    interchangeable for this objective. We retain their original row masks
    and detector names for execution. Terminal multiplicity matters, even
    though a resolved device requires no further purchases.

    The general search is combinatorial. Use small jobs, or Completion for
    certified bounds. Easy deadlines can be decided from one device alone.
    """

    def __init__(self, table: Table, *, serial: bool = False):
        if type(serial) is not bool:
            raise ValueError("serial must be a boolean")
        self._serial = serial
        self.table = table
        self._games: list[_Game] = []
        self._ids: dict[int, int] = {}
        self._tests: dict[int, dict[tuple[int, int], int]] = {}
        self._memo: dict[tuple, tuple] = {}

    def _build(self):
        """Intern local games bottom up, independently of the number of devices."""
        if self.table.full in self._ids:
            return
        intern = {}
        pending = [self.table.full]
        while pending:
            mask = pending[-1]
            if mask in self._ids:
                pending.pop()
                continue
            children = {}
            for j in self.table.splitters(mask):
                a = mask & self.table.columns[j]
                b = mask ^ a
                children[j] = (a, b)
                for child in (a, b):
                    if child not in self._ids:
                        pending.append(child)
            if pending[-1] != mask:
                continue
            tests = {}
            for j, (a, b) in children.items():
                pair = tuple(sorted((self._ids[a], self._ids[b])))
                tests.setdefault(pair, j)
            size, moves = mask.bit_count(), tuple(sorted(tests))
            key = size, moves
            if key not in intern:
                intern[key] = len(self._games)
                self._games.append(self._local(size, moves))
            self._ids[mask] = intern[key]
            self._tests[mask] = tests
            pending.pop()

    def _local(self, size, moves):
        if not moves:
            return _Game(size, (), 0, 0, None, DepthLaw((size,)))
        g = self._games
        earliest = 1 + min(g[i].earliest for m in moves for i in m)
        guarantee, safe = min((1 + max(g[i].guarantee for i in move), move) for move in moves)
        # A unique informative depth law lets us collapse a homogeneous
        # product to a polynomial power, regardless of scheduling.
        laws = set()
        for x, y in moves:
            a, b = g[x].unique_law, g[y].unique_law
            if a is None or b is None:
                break
            laws.add(_join(a, b))
            if len(laws) > 1:
                break
        else:
            return _Game(size, moves, earliest, guarantee, safe, laws.pop())
        return _Game(size, moves, earliest, guarantee, safe, None)

    def budget_limits(self, copies: int) -> tuple[int, int]:
        """Smallest budgets for any success and for guaranteed success."""
        _dimensions(copies, 0)
        self._build()
        root = self._games[self._ids[self.table.full]]
        return copies * root.earliest, copies * root.guarantee

    def _after(self, states, i, j):
        """Replace one device of type i by its child j, dropping resolved devices."""
        if self._serial:
            # Keep runs of consecutive equivalent jobs together. The new
            # partial job must remain first until it is fully resolved.
            first, n = states[0]
            tail = states[1:] if n == 1 else ((first, n - 1), *states[1:])
            if not self._games[j].moves:
                return tail
            if tail and tail[0][0] == j:
                return ((j, tail[0][1] + 1), *tail[1:])
            return ((j, 1), *tail)
        counts = dict(states)
        counts[i] -= 1
        if not counts[i]:
            del counts[i]
        if self._games[j].moves:
            counts[j] = counts.get(j, 0) + 1
        return tuple(sorted(counts.items()))

    def _visit(self, states, h):
        """Yield needed subproblems, then return the optimal count and a move.

        Counts refer only to the unresolved devices. A child that certifies
        an entire block contributes its size times the remaining count.
        """
        if not states:
            return 1, None
        g = self._games
        if h < sum(g[i].earliest * n for i, n in states):
            return 0, None
        i, n = states[0]
        if h >= sum(g[k].guarantee * m for k, m in states):
            size = prod(g[k].size ** m for k, m in states)
            return size, (i, g[i].safe_move)
        if len(states) == 1 and g[i].unique_law is not None:
            p = g[i].unique_law.through(n, h)
            return (g[i].size ** n * p.numerator) // p.denominator, (i, g[i].safe_move)

        best, choice = 0, None
        for i, _ in states[:1] if self._serial else states:
            for move in g[i].moves:
                score = 0
                for j in move:
                    child = self._after(states, i, j), h - 1
                    if child not in self._memo:
                        yield child
                    ways, _ = self._memo[child]
                    score += ways if g[j].moves else g[j].size * ways
                if score > best:
                    best, choice = score, (i, move)
        return best, choice

    def _best(self, states, h):
        # An explicit stack avoids making the job size a Python recursion limit.
        root = states, h
        if root not in self._memo:
            pending = [(root, self._visit(*root))]
            while pending:
                key, task = pending[-1]
                try:
                    child = next(task)
                except StopIteration as result:
                    self._memo[key] = result.value
                    pending.pop()
                else:
                    pending.append((child, self._visit(*child)))
        return self._memo[root]

    def value(self, copies: int, budget: int) -> Fraction:
        _dimensions(copies, budget)
        first, last = self.budget_limits(copies)
        if budget < first:
            return Fraction(0)
        if budget >= last:
            return Fraction(1)
        index = self._ids[self.table.full]
        law = self._games[index].unique_law
        if law is not None:
            return law.through(copies, budget)
        wins, _ = self._best(((index, copies),), budget)
        return Fraction(wins, self.table.n**copies)

    def choose(self, observation: PooledObservation) -> tuple[int, int] | None:
        if observation.table != self.table:
            raise ValueError("policy and observation menus differ")
        masks = observation.live
        _dimensions(len(masks), observation.remaining)
        self._build()
        games = [self._ids[s] for s in masks]
        pending = [i for i in games if self._games[i].moves]
        counts = Counter(pending)
        if (
            not counts
            or sum(self._games[i].earliest * n for i, n in counts.items()) > observation.remaining
        ):
            return None
        if all(self._games[i].unique_law is not None for i in counts):
            # Each feasible move reconstructs the parent depth polynomial
            # from its two child laws. Their product across devices is
            # invariant to scheduling, including after partial work.
            i = pending[0] if self._serial else min(counts)
            action = i, self._games[i].safe_move
        else:
            states = (
                tuple((i, len(list(xs))) for i, xs in groupby(pending))
                if self._serial
                else tuple(sorted(counts.items()))
            )
            _, action = self._best(states, observation.remaining)
        if action is None:
            return None
        i, move = action
        device = games.index(i)
        return device, self._tests[masks[device]][move]
