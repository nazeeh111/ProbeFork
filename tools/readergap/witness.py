"""Execute the attaining policies and check the necessary tests of the twin pairs."""

from collections import defaultdict

from .examples import ASSISTED, PUBLIC, capacity, placement
from .prices import require, rows, validate


def run_capacity(h, r):
    n, cols = (1 << h)+r, capacity(h, r)
    distinct = validate(n, cols, False)
    if r >= 8 and (h >= 4 or r == 8):
        require(distinct == n, "response tie")
    result = []
    for informed in (False, True):
        leaves, policy = defaultdict(list), {}
        for setting in (0, 1):
            for name, word in enumerate(rows((*cols[:-3], cols[-3+setting]), n)):
                history = []

                def read(j):
                    require(policy.setdefault(tuple(history), j) == j, "private decision")
                    require(j not in dict(history), "repetition")
                    history.append((j, word[j]))
                    return word[j]

                if h == 3:
                    j = 0
                    for _ in range(h):
                        j = 2*j+1+read((ASSISTED if informed else PUBLIC)[j])
                else:
                    a, p, w = h-1, 2*(h-1), 3*(h-1)
                    if not informed:
                        start, size = (w if read(0) else p), h-1
                    elif read(len(word)-1):
                        start, size = a, h-1
                    else:
                        start, size = (w if read(0) else 1), h-2
                    for j in range(start, start+size):
                        read(j)
                require(len(history) == h, "cost")
                leaves[tuple(history)].append((setting, name))
        s = sum(len(g) for g in leaves.values() if len({i for _, i in g}) == 1)
        a = sum(sum(t == v for t, _ in g) == 1 for v in (0, 1) for g in leaves.values())
        result.append((s, a))
    hi = (2 << h)-4
    require(result == [(hi, hi), (0, hi+1)], h, r, result)
    return [h, r, n, len(cols)-2, distinct, result]


def run_placement(h):
    n = 12*h-16
    cols = placement(h)
    validate(n, cols, True)
    ordinary, x, y, z = cols[:-4], *cols[-4:-1]
    width = len(ordinary)+1
    for v, pair in ((y, (0, 2)), (z, (1, 3))):
        worlds = rows((*ordinary, x), n)+rows((*ordinary, v), n)
        for i, w in enumerate(worlds):
            differences = {frozenset(k for k, (a, b) in enumerate(zip(w, r, strict=True)) if a != b)
                           for j, r in enumerate(worlds) if i % n != j % n}
            if i % n in pair:
                expected = {frozenset([k]) for k in (*range(h-1), width-1)}
            elif i % n in (4, 5):
                expected = {frozenset([k]) for k in range(h-1, width-1)} | {frozenset([0, 1])}
            else:
                expected = {frozenset()}
            require(expected <= differences and all(any(e <= s for e in expected)
                                                     for s in differences), "required actions", h, i)
    return [h, n, width]
