"""Three independent data paths for the exact certification value."""

from collections import Counter
from functools import cache
from itertools import combinations, product

from . import bits, require


def _columns(width, rows):
    return [
        sum(1 << i for i, word in enumerate(rows) if word & bit)
        for bit in bits((1 << width) - 1)
    ]


def direct(width, rows, h):
    """Optimize the realized number of singleton leaves, then the purchase total."""
    columns = _columns(width, rows)

    def purchase(live, depth, col):
        positive = live & col
        a, p = best(positive, depth-1)
        b, q = best(live ^ positive, depth-1)
        return a+b, p+q-live.bit_count()

    @cache
    def best(live, depth):
        if live.bit_count() < 2:
            return live.bit_count(), 0
        ans = (0, 0)
        if depth:
            for c in columns:
                if 0 < (live & c) < live:
                    ans = max(ans, purchase(live, depth, c))
        return ans

    full = (1 << len(rows)) - 1
    value = best(full, h)
    forced = [purchase(full, h, col) for col in columns]
    best.cache_clear()
    return value, forced


def terminal_data(width, rows, h):
    """Counts through h-1 and one bit per (h-1)-query cylinder.

    Compute the bit from the winning names in fixed h-test batches.
    No adaptive optimization is used here.
    """
    axes = tuple(1 << j for j in range(width))
    masks = (sum(j) for d in range(h) for j in combinations(axes, d))
    counts = {mask: Counter(w & mask for w in rows) for mask in masks}
    reachable = set()
    for chosen in combinations(axes, h):
        batch = sum(chosen)
        occupied = Counter(w & batch for w in rows)
        for outcome, size in occupied.items():
            if size == 1:
                for last in chosen:
                    prefix = batch ^ last
                    reachable.add((prefix, outcome & prefix))
    return counts, reachable


def summary(width, h, counts, reachable):
    """Use only the released prefix counts and bits to reproduce the value."""
    all_tests = (1 << width) - 1

    def ask(prefix, outcome, test):
        new = prefix | test
        a, p = best(new, outcome)
        b, q = best(new, outcome | test)
        return a+b, p+q-counts[prefix][outcome]

    @cache
    def best(prefix, outcome):
        n = counts[prefix][outcome]
        if n < 2:
            return n, 0
        if prefix.bit_count() == h-1:
            if (prefix, outcome) not in reachable:
                return 0, 0
            return (2 if n == 2 else 1), -n
        return max((0, 0), max(ask(prefix, outcome, j) for j in bits(all_tests ^ prefix)))

    answer = best(0, 0), [ask(0, 0, j) for j in bits(all_tests)]
    best.cache_clear()
    return answer


def paired(width, left, right, h):
    """Maximum combined count for one controller that sees only raw readings."""
    positives = tuple(zip(_columns(width, left), _columns(width, right), strict=True))

    @cache
    def best(a, b, depth):
        stop = int(a.bit_count() == 1) + int(b.bit_count() == 1)
        if not depth or (a | b).bit_count() < 2:
            return stop
        score = stop
        for x, y in positives:
            u, v = x & a, y & b
            if (u or v) and (u != a or v != b):
                score = max(score, best(u, v, depth-1) + best(a ^ u, b ^ v, depth-1))
        return score

    full = (1 << len(left)) - 1
    value = best(full, full, h)
    best.cache_clear()
    return value


def seed_subtrees(width, rows):
    """Try every labeled complete continuation after a first observation."""
    def count(cell, last):
        ones = sum((row >> last) & 1 for row in cell)
        return int(ones == 1) + int(ones + 1 == len(cell))

    def follow(first, answer):
        members = [row for row in rows if row >> first & 1 == answer]
        result = []
        for second in range(width):
            if second == first:
                continue
            available = [i for i in range(width) if i not in (first, second)]
            zero, one = ([w for w in members if w >> second & 1 == y] for y in (0, 1))
            for left, right in product(available, repeat=2):
                result.append((count(zero, left) + count(one, right), second, left, right))
        require(len(result) == (width-1)*(width-2)**2, "missing continuation")
        return result

    roots, branches = [], []
    for i in range(width):
        after = [follow(i, a) for a in (0, 1)]
        scores = [max(v[0] for v in part) for part in after]
        roots.append(sum(scores))
        branches.append(scores)
    return tuple(roots), branches
