"""Optimal adaptation after every prescribed initial batch of the 24-case pair."""

from functools import cache
from itertools import combinations, product

from .finite import DESIGNS, require, words


def curves(columns, n):
    rows = words(n, columns)
    width = len(columns)
    full = (1 << width) - 1

    @cache
    def opt(live, h):
        if len(live) <= 1:
            return len(live)
        if not h:
            return 0
        return max(
            opt(zero, h - 1) + opt(one, h - 1)
            for j in range(width)
            if (zero := tuple(x for x in live if not x & (1 << j)))
            and (one := tuple(x for x in live if x & (1 << j)))
        )

    cells = {}
    for b in range(width + 1):
        for tests in combinations(range(width), b):
            mask = sum(1 << j for j in tests)
            assert mask <= full
            result = {}
            for bits in product(range(2), repeat=b):
                answer = sum(x << j for x, j in zip(bits, tests, strict=True))
                cell = tuple(w for w in rows if w & mask == answer)
                if cell:
                    result[bits] = tuple(opt(cell, h) for h in range(width - b + 1))
            cells[tests] = result
    return cells


def audit():
    n, c = DESIGNS["pooled"]
    a, b = [curves((*c[:-2], last), n) for last in c[-2:]]
    count = histories = 0
    for batch in a:
        left, right = a[batch], b[batch]
        x, y = (tuple(map(sum, zip(*cell.values(), strict=True))) for cell in (left, right))
        require(x == y, "initial batch totals")
        count += len(x)
        if 5 not in batch:
            require(left == right, "conditional ordinary histories")
            histories += len(left)
    require((count, histories) == (256, 184), "coverage")
    branches = [tuple(t[5,][v,][4] for v in [0, 1]) for t in (a, b)]
    require(branches == [(9, 13), (11, 11)], "outcome of test 5")

    def policy(t, choices):
        # Tests in a key are sorted. The first purchase here is test 5.
        return sum(
            path[3]
            for y, j in enumerate(choices)
            for (_, answer), path in t[j, 5].items()
            if y == answer
        )

    policies = [[policy(t, js) for t in (a, b)] for js in [(0, 4), (4, 0), (4, 4)]]
    require(policies == [[22, 20], [20, 22], [22, 22]], "adaptive second action")
    return dict(batches=count, ordinary=histories, branches=branches, second=policies)


if __name__ == "__main__":
    print(audit())
