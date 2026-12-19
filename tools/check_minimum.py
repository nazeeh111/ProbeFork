"""Independent finite checks for the two-remaining-tests argument.

Run at the repository root with python3 -B -m tools.check_minimum.
No use of the package's planning or scoring code.
"""

from collections import Counter
from functools import cache
from itertools import combinations
from probefork.hierarchy import lift 


def require(condition):
    if not condition:
        raise AssertionError("measurement count check failed")


def pack(words):
    words = tuple(words)
    require(len(set(words)) == len(words))
    return sum(1 << w for w in words)


def unpack(support):
    while support:
        bit = support & -support
        yield bit.bit_length() - 1
        support ^= bit


def projected_counts(support, mask):
    return Counter(word & mask for word in unpack(support))


def check_pair(pair, m, k):
    a, b = pair
    require(a.bit_count() == b.bit_count() > 0)
    for mask in range(1 << m):
        x, y = (projected_counts(s, mask) for s in pair)
        require(sorted(x.values()) == sorted(y.values()))
        if mask.bit_count() <= k:
            require(x == y)


def solver(m, budget, collapse=False):
    """Return optimal forced-root counts, optionally summed over a common tree."""
    all_tests = (1 << m) - 1
    on = {
        j: pack(w for w in range(1 << m) if w & j)
        for j in (1 << i for i in range(m))
    }

    def scores(tests, cells):
        return tuple(
            best(tests ^ j, tuple(cell & col for cell in cells))
            + best(tests ^ j, tuple(cell & ~col for cell in cells))
            for j, col in on.items()
            if tests & j
        )

    @cache
    def best(tests, cells):
        if tests.bit_count() == m - budget:
            if collapse:
                require(len(cells) == 1 and tests.bit_count() == 2)
                return (0, 1, 2, 1, 0)[cells[0].bit_count()]
            return sum(cell.bit_count() == 1 for cell in cells)
        return max(scores(tests, cells))

    return lambda *cells: scores(all_tests, cells)


def exhaustive_four():
    # Include all nonempty supports, even those with no strictly improving test.
    m = 4
    direct, reduced = solver(m, 3), solver(m, 2, collapse=True)
    cylinders = []
    for a, b in combinations(range(m), 2):
        mask = 1 << a | 1 << b
        for value in (0, 1 << a, 1 << b, mask):
            cylinders.append(pack(w for w in range(1 << m) if w & mask == value))
    by_law = {}
    for support in range(1, 1 << (1 << m)):
        law = bytes((support & c).bit_count() for c in cylinders)
        actual = direct(support)
        require(actual == reduced(support))
        require(by_law.setdefault(law, actual) == actual)
    print(f"m=4  all 65535 nonempty supports  {len(by_law)} labeled pair-count laws")


def last_query_example(k):
    # Two ordinary bits are low, k other bits are high. Only bit k+1 changes.
    return tuple(
        pack(
            4 * y + suffix
            for y in range(1 << k)
            for suffix in (1, 3 * ((y.bit_count() + arm) % 2))
        )
        for arm in (0, 1)
    )


def check_last_query(k):
    m, n = k + 2, 1 << (k + 1)
    pair = last_query_example(k)
    check_pair(pair, m, k)
    old = (1 << (m - 1)) - 1
    require(len(projected_counts(pair[0], old)) < n)
    direct, reduced = solver(m, k + 1), solver(m, k, collapse=True)
    for support in pair:
        scores = direct(support)
        require(scores == reduced(support))
        require(max(scores) == n)
        for j in range(m):
            projected = projected_counts(support, ((1 << m) - 1) ^ (1 << j))
            require(sum(c == 1 for c in projected.values()) == n // 2)
    combined = direct(*pair)
    require(combined == (n,) * m)
    print(f"k={k}  m={m}  adaptive={n}/{n} each  common sum={max(combined)}/{2*n}")


def check_prefixes():
    expected = {
        16: (
            "deb",
            (
                (5, (0, 1, 0), (0, 0, 0)),
                (5, (0, 0, 1), (0, 0, 1)),
                (2, (2, 2, 0), (2, 2, 2)),
                (4, (0, 0, 1), (0, 0, 0)),
            ),
        ),
        10: (
            "eca",
            (
                (2, (2, 0, 2), (2, 2, 2)),
                (4, (0, 1, 0), (0, 0, 0)),
                (2, (2, 0, 2), (0, 0, 2)),
                (2, (0, 2, 2), (2, 2, 2)),
            ),
        ),
    }
    for seed, (prefix, witness) in expected.items():
        arms = [t.rows() for t in lift(2, seed)]
        first, left, right = map("abcde".index, prefix)
        for i, (size, *vectors) in enumerate(witness):
            x, y = divmod(i, 2)
            second = (left, right)[x]
            for rows, scores in zip(arms, vectors):
                cell = [r for r in rows if (r[first], r[second]) == (x, y)]
                actual = tuple(
                    sum(sum(r[j] == bit for r in cell) == 1 for bit in (0, 1))
                    for j in range(5)
                    if j not in (first, second)
                )
                require((len(cell), actual) == (size, scores))
        print(f"seed={seed}  prefix={prefix}  all final-purchase scores verified")


def check_separation(k, seed):
    m = k + 3
    pair = tuple(
        pack(sum(value << i for i, value in enumerate(row)) for row in table.rows())
        for table in lift(k, seed)
    )
    check_pair(pair, m, k)
    direct = solver(m, k + 1)
    counts = tuple(max(direct(support)) for support in pair)
    base = (5, 4) if seed == 16 else (7, 6)
    require(counts == tuple(value << (k - 2) for value in base))
    print(f"k={k}  m={m}  seed={seed}  adaptive counts={counts}")


if __name__ == "__main__":
    check_prefixes()
    exhaustive_four()
    for k in range(2, 6):
        check_last_query(k)
        for seed in (16, 10):
            check_separation(k, seed)
