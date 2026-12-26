"""Small public planners, with the permitted test set fixed before planning."""

from functools import cache
from itertools import combinations
import numpy as np

RULES = ("priority", "entropy", "fixed", "pair", "rollout", "split", "replan", "dp")
START = (1 << 32) - 1


def plans(columns, order):
    """A test column has one bit per possible (setting, specimen) world."""

    def now(live):
        names = (live & 65535) | (live >> 16)
        return live.bit_count() if names.bit_count() == 1 else 0

    def children(live, j):
        positive = live & columns[j]
        return live ^ positive, positive

    @cache
    def legal(live):
        return tuple(j for j in order if 0 < (live & columns[j]) < live)

    @cache
    def entropy(live):
        return max(legal(live), key=lambda j: min(x.bit_count() for x in children(live, j)))

    @cache
    def forecast(live, h):
        if not h or not legal(live):
            return now(live)
        return sum(forecast(s, h - 1) for s in children(live, entropy(live)))

    @cache
    def optimal(live, h):
        best = (now(live), 0, -1)
        for j in legal(live) if h else ():
            u, v = (optimal(s, h - 1) for s in children(live, j))
            value = u[0] + v[0], u[1] + v[1] - live.bit_count()
            if value > best[:2]:
                best = (*value, j)
        return best

    @cache
    def batch(live, size):
        permitted = legal(live)

        def score(choice):
            cells = [live]
            for test in choice:
                cells = [t for s in cells for t in children(s, test) if t]
            return sum(map(now, cells))

        cases = combinations(permitted, min(size, len(permitted)))
        tests = max(cases, key=score)
        return score(tests), tests

    # Each candidate first purchase is evaluated under a separate best
    # nonadaptive pair on each side. Ties take the first by priority.
    root = max(order, key=lambda j: sum(batch(s, 2)[0] for s in children(START, j)))

    def tree(rule):
        moves = [-1] * 7

        def visit(live, h, i, prescribed):
            valid = legal(live)
            if h == 0 or not valid:
                return
            if rule == "priority":
                j = valid[0]
            elif rule == "entropy":
                j = entropy(live)
            elif rule == "rollout":
                j = max(valid, key=lambda x: sum(forecast(s, h - 1) for s in children(live, x)))
            elif rule == "dp":
                j = optimal(live, h)[2]
            elif h == 3 and rule in ("split", "replan"):
                j = root
            elif rule in ("pair", "replan"):
                j = batch(live, min(2, h))[1][0]
            else:
                if prescribed is None:
                    prescribed = batch(live, h)[1]
                j = next((a for a in prescribed if a in valid), -1)
            moves[i] = j
            if j >= 0:
                for answer, s in enumerate(children(live, j)):
                    visit(s, h - 1, 2 * i + 1 + answer, prescribed)

        visit(START, 3, 0, None)
        return moves

    result = [tree(name) for name in RULES]
    for lookup in (legal, entropy, forecast, optimal, batch):
        lookup.cache_clear()
    return result


def classical(grid, order, blocked):
    policy = [
        plans(words, tuple(x for x in rank if x != skip))
        for words, rank, skip in zip(grid.test.tolist(), order.tolist(), blocked, strict=True)
    ]
    return np.asarray(policy, dtype=np.int8).transpose(1, 0, 2)
