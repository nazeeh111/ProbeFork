"""Priority-exact replay from maximizing test sets.

Each permutation is a single global tie order shared between both settings
and reused throughout an experiment. Candidate masses are integer counts.
"""

from functools import cache
from itertools import permutations

import numpy as np

from . import require


@cache
def priorities(width):
    """Winners[subset,p] is the first member of subset in permutation p."""
    orders = np.asarray(list(permutations(range(width))), dtype=np.uint8)
    winners = np.zeros((1 << width, len(orders)), dtype=np.uint8)
    for word in range(1, 1 << width):
        selected = np.argmax((word >> orders) & 1, axis=-1)
        winners[word] = orders[np.arange(len(orders)), selected]
    return winners


def integer_max(score, legal):
    """Bit mask of all legal maximizers. Zero indicates a terminal state."""
    powers = 1 << np.arange(legal.shape[-1], dtype=np.uint16)
    best = np.where(legal, np.asarray(score, dtype=np.int32), -20000).max(axis=-1, keepdims=True)
    return (((score == best) & legal) @ powers).astype(np.uint8)


def admissible(chosen, legal):
    require(chosen.shape == legal.shape and chosen.dtype == np.uint8, "wrong mask format")
    require(not ((chosen & ~legal) != 0).any(), "nonsplitting action")
    require(np.array_equal(chosen > 0, legal > 0), "missing decision")


class Replay:
    """Evaluate all prefixes and maintain the population on every reached branch."""

    def __init__(self, cases):
        self.cases = cases
        self.win = priorities(cases.m)
        self.ranks = np.arange(self.win.shape[1])
        self.owners = np.arange(cases.arms)[:, None]
        self.first = cases.count.sum(axis=-1, dtype=np.int16).max(axis=2)
        self.mid = cases.count.swapaxes(2, 3)
        self.low = cases.count[..., None] - cases.ones
        self.yield3 = (self.low == 1).astype(np.int16) + (cases.ones == 1)
        self.third = np.minimum(self.low, cases.ones)
        self.mid_size = self.mid.min(axis=-1)
        self.legal = tuple(
            integer_max(0, allowed)
            for allowed in (self.first.min(axis=-1) > 0, self.mid_size > 0, self.third > 0)
        )
        require(np.array_equal(self.legal[1] != 0, self.first > 1), "second mask")
        require(np.array_equal(self.legal[2] != 0, cases.count > 1), "third mask")
        self.charge = np.where(self.mid > 1, self.mid, 0).sum(axis=-1, dtype=np.int16)
        self.cost2 = self.charge + np.where(self.first[..., None] > 1, self.first[..., None], 0)

    def finish(self, third):
        """Use an order-independent payoff iff all tied final moves earn the same amount."""
        admissible(third, self.legal[2])
        powers = 1 << np.arange(self.cases.m, dtype=np.uint8)
        tied = (third[..., None] & powers) != 0
        outcomes = np.where(tied, self.yield3, 0).max(axis=-1)
        if np.any(tied & (self.yield3 != outcomes[..., None])):
            return None
        outcomes[self.cases.count == 1] = 1
        return outcomes.sum(axis=-1, dtype=np.int16).swapaxes(2, 3)

    def middle(self, second, third, roots):
        """Return certificates and purchases contributed after each first reading."""
        s = self.owners
        won = np.zeros(roots.shape, dtype=np.int16)
        paid = np.full(roots.shape, self.cases.n, dtype=np.int16)
        lucky = self.finish(third)
        admissible(second, self.legal[1])
        for b in range(2):
            choices = self.win[second[s, roots, b], self.ranks]
            size = self.first[s, roots, b]
            paid += np.where(size == 1, 0, self.cost2[s, roots, b, choices])
            won += size == 1
            if lucky is not None:
                won += np.where(size == 1, 0, lucky[s, roots, b, choices])
            else:
                for c in range(2):
                    key = s, roots, choices, b, c
                    n = self.cases.count[key]
                    last = self.win[third[key], self.ranks]
                    payoff = self.yield3[(*key, last)]
                    won += np.where(size == 1, 0, np.where(n == 1, 1, payoff))
        return won, paid

    def replay(self, opening, second, third):
        """A priority-specific opening can also represent a planning policy."""
        require(opening.dtype == np.uint8, "opening mask format")
        if opening.ndim == 1:
            admissible(opening, self.legal[0])
            first = self.win[opening]
        else:
            require(opening.shape == (self.cases.arms, len(self.ranks)), "opening dimensions")
            admissible(opening, np.broadcast_to(self.legal[0][:, None], opening.shape))
            first = self.win[opening, self.ranks]
        hit, cost = self.middle(second, third, first)
        return self.package(first, hit, cost)

    def package(self, first, solved, tests):
        """Fields are chosen opening, certified count, total tests, opening ceiling."""
        optimal = self.cases.forced[self.owners, first]
        require(np.all((0 <= solved) & (solved <= optimal)), "forced upper bound")
        n = self.cases.n
        require(np.all((n <= tests) & (tests <= 3 * n)), "charges outside budget")
        return np.stack((first, solved, tests, optimal), axis=-1).astype(np.uint8)


def literal(words, order, opening, second, final):
    """Replay one tree by tracing each name all the way to the reader."""
    solved = 0
    cost = 0
    m = len(order)
    root = None
    for target in words:
        live = list(words)
        node = opening
        path = []
        for _ in range(3):
            if len(live) == 1:
                break
            require(node and int(node) < 1 << m, "terminal or invalid mask at active node")
            choices = [j for j in order if node >> j & 1]
            require(
                all(len({w >> j & 1 for w in live}) == 2 for j in choices),
                "constant on a reached path",
            )
            j = choices[0]
            bit = target >> j & 1
            live = [w for w in live if w >> j & 1 == bit]
            path.append((j, bit))
            if len(path) == 1:
                root = j
                node = second[j, bit]
            elif len(path) == 2:
                node = final[root, j, path[0][1], bit]
        solved += len(live) == 1
        cost += len(path)
    return root, solved, cost
