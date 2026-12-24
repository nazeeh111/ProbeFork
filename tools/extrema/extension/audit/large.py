"""Exercise nonvacuous weight-criterion instances without expanding the parity cube.

Store each group by its test columns on the common rows. A regular purchase
uses one group and turns its other columns into comparisons against constants.
Permutation of groups and complementing every physical test in one group are
exact symmetries when the parity is adjusted. The residual cube itself is
specified by the number of unmeasured groups and the conditioned parity.
"""

from collections import Counter
from functools import cache
from itertools import product
from math import isqrt
from random import Random


def run(name, d, extras, data, verify=False):
    group = tuple(range(d)) + extras
    parts = tuple(tuple(j for j, k in enumerate(group) if k == i) for i in range(d))
    n = sum(len(part) == 1 for part in parts)
    T = max(0, n - max(10, (isqrt(8 * n + 1) - 1) // 2))

    def word(x, defects):
        raw = sum(((x >> g) & 1) << j for j, g in enumerate(group) if g >= 0)
        return raw ^ (defects << d)

    rows = tuple(word(x, z) for x, z in data)
    assert len(set(rows)) == len(rows)
    h_full = (1 << len(rows)) - 1
    cols = tuple(sum(((w >> j) & 1) << i for i, w in enumerate(rows)) for j in range(d + 2))
    root = tuple(tuple(cols[j] for j in part) for part in parts)
    fixed = tuple(cols[j] for j, g in enumerate(group) if g < 0)
    weights = []
    for frame in product(*parts):
        sites = Counter(w & sum(1 << j for j in frame) for w in rows)
        weights.append(
            tuple(
                sum(1 if x.bit_count() % 2 == t else m - 1 for x, m in sites.items())
                for t in (0, 1)
            )
        )
    if not verify:
        assert len(rows) > n - 2 and set(weights) == {(T, T)}
        assert all(c and c != h_full for c in cols[:d])

    @cache
    def only(h, b):
        s = h.bit_count()
        if s <= b + 1:
            return 0
        if not b:
            return s
        return min(only(h & c, b - 1) + only(h & ~c, b - 1) for c in cols if h & c and h & ~c)

    def canonical(h, groups, fixed):
        oriented = []
        rev = 0
        for part in groups:
            a = tuple(sorted(c & h for c in part))
            b = tuple(sorted(~c & h for c in part))
            rev ^= int(a > b)
            oriented.append(min(a, b))
        return tuple(sorted(oriented)), tuple(sorted(c & h for c in fixed)), rev

    def choices(h, groups, fixed):
        for i, part in enumerate(groups):
            if i and groups[i - 1] == part:
                continue
            left = groups[:i] + groups[i + 1 :]
            for j, c in enumerate(part):
                if j and part[j - 1] == c:
                    continue
                spare = part[:j] + part[j + 1 :]
                yield (
                    (h & ~c, left, fixed + spare),
                    (h & c, left, fixed + tuple(h ^ s for s in spare)),
                )

    def evaluate(h, groups, fixed, b):
        if not h:
            x = len(groups)
            v = 0 if b >= x - 1 else 1 << (x - 1)
            return v, v
        if b == 0:
            s = h.bit_count()
            n = len(groups)

            def loss(k):
                return k if k >= 2 else 0

            if n:
                v = loss(s + (1 << (n - 1)))
                return v, v
            return loss(s + 1), loss(s)
        groups, fixed, rev = canonical(h, groups, fixed)
        out = game(h, groups, fixed, b)
        return out[::-1] if rev else out

    @cache
    def game(h, groups, fixed, b):
        assert b > 0 and b <= len(groups)
        n = len(groups)
        best = [h.bit_count() + (1 << (n - 1))] * 2
        for j, c in enumerate(fixed):
            if j and fixed[j - 1] == c:
                continue
            y = only(h & c, b - 1)
            v = evaluate(h & ~c, groups, fixed[:j] + fixed[j + 1 :], b - 1)
            best = [min(best[t], v[t] + y) for t in (0, 1)]
        if max(best):
            for no, yes in choices(h, groups, fixed):
                x = evaluate(*no, b - 1)
                if x[0] >= best[0] and x[1] >= best[1]:
                    continue
                y = evaluate(*yes, b - 1)
                best = [min(best[t], x[t] + y[1 - t]) for t in (0, 1)]
                if not max(best):
                    break
        return tuple(best)

    def estimate(h, groups, fixed):
        if h.bit_count() <= 1:
            return 0
        groups, fixed, _ = canonical(h, groups, fixed)
        return floor(h, groups, fixed)

    @cache
    def floor(h, groups, fixed):
        best = 2 * h.bit_count()
        for no, yes in choices(h, groups, fixed):
            if len(groups) == 1:
                m = 0
                for e, _, (a, b) in (no, yes):
                    m += int(bool(e & a & ~b) and bool(e & b & ~a))
                v = 2 * m - int(m == 2 and len(groups[0]) < 3)
            else:
                v = estimate(*no) + estimate(*yes)
            best = min(best, v)
            if best == 0:
                break
        return best

    L = estimate(h_full, root, fixed)
    answer = evaluate(h_full, root, fixed, d)
    assert L <= min(answer)
    if L == min(answer):
        assert answer == (L, L)
    if not verify:
        print(
            name,
            "d",
            d,
            "n",
            n,
            "H",
            len(rows),
            "weights",
            weights,
            "L",
            L,
            "losses",
            answer,
            "game states",
            game.cache_info().currsize,
            flush=True,
        )
        assert max(answer) <= L + 1 and answer[0] == answer[1]
    else:

        @cache
        def brute(words, b):
            if len(words) <= 1:
                return 0
            if not b:
                return len(words)
            return min(
                sum(brute(tuple(w for w in words if (w >> j) & 1 == x), b - 1) for x in (0, 1))
                for j in range(d + 2)
            )

        actual = tuple(
            brute(rows + tuple(word(x, 0) for x in range(1 << d) if x.bit_count() % 2 == t), d)
            for t in (0, 1)
        )
        assert actual == answer, (d, extras, data, actual, answer)
        brute.cache_clear()
    game.cache_clear()
    floor.cache_clear()
    only.cache_clear()


def blocks(start, sizes):
    result = []
    for v in sizes:
        result.append(((1 << v) - 1) << start)
        start += v
    return result


def combinations(blocks):
    return [
        sum(take * value for take, value in zip(flags, blocks))
        for flags in product((0, 1), repeat=len(blocks))
    ]


if __name__ == "__main__":
    rng = Random(722)
    for d in (2, 3, 4, 5):
        for extras in ((-1, -1), (-1, 0), (0, 0), (0, 1)):
            for _ in range(25):
                data = rng.sample(list(product(range(1 << d), (1, 2, 3))), rng.randrange(3, 13))
                run("control", d, extras, data, True)
    print("400 direct small-instance controls passed", flush=True)

    centers = [(x, c) for x in range(4) for c in (1, 2)]
    leaves = [(u ^ a, 3) for u in blocks(2, [4, 4, 3, 3, 3]) for a in (0, 1)]
    run("two mixed edges", 19, (-1, -1), centers + leaves)

    centers = [(x, c) for x in (0, 1) for c in (1, 2)]
    even = combinations(blocks(1, [2, 2, 4]))[1:]
    odd = [x for x in combinations(blocks(9, [1, 2, 2, 5])) if x.bit_count() % 2][:7]
    run(
        "one mixed edge, disjoint heavy supports",
        19,
        (-1, -1),
        centers + [(x, 3) for x in even + odd],
    )

    # One multi-member key. All other singleton patterns occur once.
    even = combinations(blocks(1, [2, 2, 5]))[1:]
    leaves = [(x ^ a, 3) for x in even for a in (0, 1)]
    centers = [(x, c) for x in (0, 1 << 19) for c in (1, 2)]
    # Filler patterns occupy all nineteen singleton coordinates.
    ext = sum(1 << j for j in range(10, 19))
    leaves = [(x ^ (ext if x & 2 else 0), z) for x, z in leaves]
    run("one key, two copies", 20, (19, -1), centers + leaves)
    run("one key, three copies", 20, (19, 19), centers + leaves)

    # Every singleton pattern has <=2 rows, and some are mixed under
    # the initially chosen frame. Vary both copied bits on the common set.
    B = blocks(1, [3, 4, 5, 6])
    leaves = [(x ^ a ^ ((3 << 19) if x else 0), c) for x in B for a in (0, 1) for c in (1, 2)]
    run("two copied groups, no key", 21, (19, 20), leaves + [(0, 3), (1, 3)])
    leaves = [(x ^ a ^ ((3 << 19) if x else 0), c) for x in B[:2] for a in (0, 1) for c in (1, 2)]
    for a in (0, 1):
        leaves += [(B[2] ^ a, c) for c in (1, 2, 3)]
        leaves += [(B[3] ^ a, c) for c in (1, 2)]
    run("two copied groups, two keys", 21, (19, 20), leaves)
