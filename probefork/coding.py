"""Exact noninteractive clarification on small instruments.

A controller knows a report and the deterministic encoders. Each encoder
sees the count table of one batch. What is the *least total* number of
bits that guarantees a specified result for every possible instrument?
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import combinations
from typing import Literal

from .batches import Batch, BatchMargins, Counts, _counts_on
from .completions import completions, EnumerationLimit
from .core import History, Table, indices
from .oracle import Oracle, Value

Task = Literal["count", "value", "openings", "policy", "joint"]


@dataclass(frozen=True)
class Question:
    """Ask if the number of all-zero responses lies in a specified set."""

    batch: Batch
    yes: Counts

    def ask(self, table: Table) -> int:
        return int(_counts_on(table, self.batch)[0] in self.yes)


@dataclass(frozen=True)
class Answer:
    """The requested outputs. A tree is () for stop or (test, zero, one)."""

    count: int | None = None
    value: Value | None = None
    openings: tuple[Value, ...] | None = None
    tree: tuple | None = None

    def choose(self, history: History = ()) -> int | None:
        node = self.tree
        if node is None:
            raise ValueError("no policy requested")
        for t, bit in history:
            if (not node or type(t) is not int or t != node[0]
                    or type(bit) is not int or bit not in (0, 1)):
                raise ValueError("history departs from the policy")
            node = node[bit+1]
        return node[0] if node else None


@dataclass(frozen=True)
class LocalCode:
    """One fixed-length shortest code for this report and task."""

    task: Task
    questions: tuple[Question, ...]
    answers: tuple[tuple[Counts, Answer], ...]
    # Each inner tuple indexes a group requiring at least one distinction.
    conflicts: tuple[tuple[int, ...], ...]
    work: int

    def send(self, table: Table) -> Counts:
        """Encode a table already known to have this code's public report."""
        return tuple(q.ask(table) for q in self.questions)

    def read(self, bits: Counts) -> Answer:
        if (type(bits) is tuple and len(bits) == len(self.questions)
                and all(type(v) is int and v in (0, 1) for v in bits)):
            for msg, result in self.answers:
                if msg == bits:
                    return result
        raise ValueError("invalid or unused codeword")


def _minimum(clauses, tick):
    """Minimum hitting set. A bit mask encodes each disjunction of usable tests."""
    reduced = []
    for row in sorted(clauses, key=lambda v: (v.bit_count(), v)):
        tick()
        if not any(prev & row == prev for prev in reduced):
            reduced.append(row)
    # At least one test of the shortest remaining clause must be bought.
    @cache
    def solve(todo):
        tick()
        if not todo:
            return ()
        return min(
            ((i, *solve(tuple(c for c in todo if not c >> i & 1)))
             for i in indices(todo[0])),
            key=len,
        )
    return tuple(sorted(solve(tuple(reduced)))), reduced


def _tests(batches, rows, limit):
    """All dichotomies of all nonconstant fields modulo bit complementation."""
    tests, vectors = [], []
    for i, batch in enumerate(batches):
        keys = sorted({row[i] for row in rows})
        if (1 << (len(keys)-1))-1 > limit-len(tests):
            raise EnumerationLimit("too many candidate binary questions")
        for subset in range(1, 1 << (len(keys)-1)):
            yes = tuple(keys[j+1] for j in indices(subset))
            tests.append(Question(batch, yes))
            vectors.append(sum(1 << t for t, row in enumerate(rows) if row[i] in yes))
    return tests, vectors

class Clarification:
    """Price local binary messages over the full set of compatible supports.

    A bit may depend arbitrarily on one h-table, with its function and
    position fixed by the public report. The code need only work on the
    report in question. Use small instances. EnumerationLimit never means
    an output is impossible. Increase the limit to attempt a larger search.
    """

    def __init__(self, report: BatchMargins, *, limit=250_000):
        self.report = report
        self.family = family = completions(report, limit=limit)
        if not family.supports:
            raise ValueError("no globally compatible support")
        batches = tuple(combinations(range(report.width), report.budget))
        # A zero-cell count fixes the whole batch table given its faces.
        # Equal vectors therefore imply the same possible decisions.
        grouped = {}
        for i, table in enumerate(family.tables()):
            key = tuple(_counts_on(table, j)[0] for j in batches)
            grouped.setdefault(key, (i, table))
        self.representatives = tuple(i for i, _ in grouped.values())
        self._cases = tuple(Oracle(t) for _, t in grouped.values())
        self._tests, self._yes = _tests(batches, grouped, limit)
        self._rows = tuple(sum(1 << t for t, bit in enumerate(self._yes) if bit >> i & 1)
                           for i in range(len(self._cases)))
        self._choices = cache(self._optimal)
        self.values = tuple(case.value(report.budget) for case in self._cases)
        self.openings = tuple(case.q(report.budget) for case in self._cases)

    def _optimal(self, history):
        """For each possible purchase, bit mask of cases where it is optimal."""
        m = self.report.width
        allowed = [0]*(m+1)
        left = self.report.budget-len(history)
        for i, solver in enumerate(self._cases):
            table = solver.table
            live = table.full
            for j, b in history:
                live &= table.columns[j] if b else ~table.columns[j]
            if not live or not left:
                allowed[m] |= 1 << i
                continue
            best = solver.value(left, live)
            if best.neg_cost == 0:
                allowed[m] |= 1 << i
            else:
                for j, q in enumerate(solver.q(left, live)):
                    if q == best:
                        allowed[j] |= 1 << i
        return tuple(allowed)

    def _tree(self, group, tick):
        """Intersect optimal tree languages, pruning whole histories at once."""
        @cache
        def visit(history):
            tick()
            if len(history) == self.report.budget:
                return ()
            actions = self._choices(history)
            if group & ~actions[-1] == 0:
                return ()
            for j, allowed in enumerate(actions[:-1]):
                if group & ~allowed:
                    continue
                branches = tuple(visit(tuple(sorted((*history, (j, b))))) for b in range(2))
                if None not in branches:
                    return (j, *branches)
            return None
        return visit(())

    def _numeric(self, task):
        if task == "count":
            return tuple(v.solved for v in self.values)
        if task == "value":
            return self.values
        if task == "openings":
            return self.openings
        if task == "joint":
            return tuple(zip(self.values, self.openings, strict=True))
        if task == "policy":
            return (None,)*len(self.values)
        raise ValueError("choose count, value, openings, policy or joint")

    def solve(self, task: Task = "joint", *, limit=250_000) -> LocalCode:
        """Optimize the *total* bit count for a task. Purchases break score ties.

        Count gives the primary score, value includes cost, openings gives
        every forced value, policy supplies a common optimal tree per message,
        joint gives all four. The limit caps search operations, separately
        from the support enumeration and question cap at initialization.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("provide a positive search limit")
        numeric = self._numeric(task)
        needs_policy = task in ("policy", "joint")
        work = 0
        clauses = {}

        def tick():
            nonlocal work
            work += 1
            if work > limit:
                raise EnumerationLimit(f"exceeded {limit} code search steps")

        def separate(members):
            a, *rest = members
            cover = 0
            for other in rest:
                cover |= self._rows[a] ^ self._rows[other]
            if not cover:
                raise RuntimeError("incompatible answers on identical input tables")
            clauses.setdefault(cover, tuple(self.representatives[i] for i in members))

        if task != "policy":
            for i, a in enumerate(numeric):
                for j in range(i):
                    tick()
                    if numeric[j] != a:
                        separate((j, i))

        while True:
            picked, constraints = _minimum(clauses, tick)
            groups = {}
            for i, row in enumerate(self._rows):
                msg = tuple((row >> j) & 1 for j in picked)
                groups[msg] = groups.get(msg, 0) | (1 << i)
            answers = []
            for msg, group in groups.items():
                tick()
                tree = self._tree(group, tick) if needs_policy else None
                if needs_policy and tree is None:
                    # No common policy. Shrink this obstruction before adding
                    # a constraint. Every successful code must split it.
                    for i in indices(group):
                        rest = group ^ (1 << i)
                        if rest and self._tree(rest, tick) is None:
                            group = rest
                    separate(indices(group))
                    continue
                r = (group & -group).bit_length()-1
                answer = Answer(
                    self.values[r].solved if task in ("count", "joint") else None,
                    self.values[r] if task in ("value", "joint") else None,
                    self.openings[r] if task in ("openings", "joint") else None, tree,
                )
                answers.append((msg, answer))
            if len(answers) == len(groups):
                return LocalCode(task, tuple(self._tests[i] for i in picked),
                                 tuple(sorted(answers)), tuple(clauses[c] for c in constraints), work)
