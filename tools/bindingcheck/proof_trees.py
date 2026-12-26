"""Literal interpretations of the attaining policies."""

from .independent import unpack, build
from collections import Counter
from itertools import product


def recover_seed(rows):
    m = len(rows[0]) - 1
    for second, z, o in product(range(m), repeat=3):
        if second == z or second == o:
            continue
        leaves = Counter((r[second], r[(z, o)[r[second]]]) for r in rows if not r[m])
        if sum(n == 1 for n in leaves.values()) == 2:
            return second, z, o
    raise ValueError("no paid-share branch")


def program(rows, side, d, opening):
    u, v = side, 1 - side
    m = len(rows[0]) - 1
    tag = tuple(range(m, m + d))
    code = tuple(range(m + d, m + 2 * d))
    e = m + 2 * d
    y, a, b = 2, 3, 4
    paid, left, right = recover_seed(rows)
    outcomes = Counter()
    choices = {}
    for row in build(rows, d, True):
        path = []

        def take(j):
            assert j not in {k for k, _ in path}
            assert choices.setdefault(tuple(path), j) == j
            path.append((j, row[j]))
            return row[j]

        def buy(js):
            return sum(take(j) for j in js)

        def baseline():
            if take(u):
                take(v if take(b) else y)
            else:
                take(y if (take(e) ^ sum(row[t] for t in tag) % 2) else a)

        if opening == "U":
            if take(u):
                if take(b):
                    buy(tag if take(v) else code)
                else:
                    take(y)
                    buy(tag)
            elif d >= 2 and not buy(tag[:2]):
                buy(code)
            else:
                buy(tag[2:] if d >= 2 else tag)
                take(y if (take(e) ^ sum(row[t] for t in tag) % 2) else a)
        elif opening == "V":
            if take(v):
                if take(b):
                    buy(tag if take(u) else code)
                else:
                    take(y)
                    buy(tag)
            elif take(u):
                buy(code)
            else:
                take(a)
                buy(tag)
        elif opening == "first tag":
            if buy(tag[:2]):
                buy(tag[2:])
                baseline()
            elif d == 1 and not take(e):
                take(right if take(paid) else left)
            else:
                take(u)
                buy(code)
        assert len(path) <= d + 3
        outcomes[tuple(path)] += 1
    return sum(v == 1 for v in outcomes.values())


def run():
    for name in ("opening7", "pinned8"):
        for side, seed in enumerate(unpack(name)):
            totals = []
            for d in range(1, 8):
                k = 1 << d
                counts = [program(seed, side, d, action) for action in ("U", "V", "first tag")]
                assert counts == [11 * k // 2 - 2, 5 * k - 2, 5 * k - 2], (name, side, d, counts)
                totals.append(counts)
            print(name, side, totals)
    print("84 explicit trees reach the claimed counts at every order through 9.")


if __name__ == "__main__":
    run()
