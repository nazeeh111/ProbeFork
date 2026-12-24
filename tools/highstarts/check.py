"""Direct projection and tree checks on paired rows, without using the search code."""

from collections import Counter


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def test_bits(mask):
    while mask:
        i = mask & -mask
        yield i
        mask -= i


def columns(words, m):
    return {1 << j: sum(1 << i for i, w in enumerate(words) if w >> j & 1) for j in range(m)}


def partition(batch, full, left, right):
    """Return aligned response cells, including empty cells, as bitsets of names."""
    cells = [(0, full, full)]
    for test in test_bits(batch):
        a = left[test]
        b = right[test]
        out = []
        for answer, x, y in cells:
            out.append((answer, x & ~a, y & ~b))
            out.append((answer | test, x & a, y & b))
        cells = out
    return cells


def optimize(leaves, m, budget):
    """Work backwards from singleton indicators on all budget-sized batches."""
    full = (1 << m) - 1
    deeper = leaves
    seed = []
    for depth in range(budget - 1, 0, -1):
        current = {}
        for mask in range(1, full + 1):
            if mask.bit_count() != depth:
                continue
            best = {}
            for test in test_bits(full ^ mask):
                child = deeper[mask | test]
                for value, x in child.items():
                    if value & test:
                        continue
                    score = x + child[value | test]
                    if score > best.get(value, -1):
                        best[value] = score
                    # Check the attaining prefix used by arm A in the family.
                    if m == 7 and mask == 64 and ((value, test) in ((0, 16), (64, 8))):
                        seed.append((value, score))
            current[mask] = best
        deeper = current
    forced = [deeper[t][0] + deeper[t][t] for t in test_bits(full)]
    return forced, [score for _, score in sorted(seed)]


def inspect(k, paired):
    m, budget = k + 4, k + 1
    n = len(paired)
    a, b = zip(*paired, strict=True)
    require(n == len(set(a)) == len(set(b)), "repeated complete word")
    require(all(0 <= x < 1 << m for x in (*a, *b)), "out-of-range complete word")
    require(all((x ^ y) in (0, 1 << (m - 1)) for x, y in paired), "ordinary column changed")
    left, right = columns(a, m), columns(b, m)
    full = (1 << n) - 1
    terminal_a, terminal_b = {}, {}
    fixed, checked_cells = 0, 0
    different = []
    for batch in range(1 << m):
        depth = batch.bit_count()
        cells = partition(batch, full, left, right)
        checked_cells += len(cells)
        hist = Counter()
        single_a = single_b = 0
        same_law = True
        for _, x, y in cells:
            u, v = x.bit_count(), y.bit_count()
            if u != v:
                same_law = False
                hist[u] += 1
                hist[v] -= 1
            if u == 1:
                single_a |= x
            if v == 1:
                single_b |= y
        require(not any(hist.values()), f"profile on batch {batch}")
        require(single_a == single_b, f"names on batch {batch}")
        require(same_law or depth > k, f"labeled counts on batch {batch}")
        if depth <= budget:
            fixed = max(fixed, single_a.bit_count())
        if depth == budget:
            if not same_law:
                different.append(batch)
            terminal_a[batch] = {v: int(x.bit_count() == 1) for v, x, _ in cells}
            terminal_b[batch] = {v: int(y.bit_count() == 1) for v, _, y in cells}
    require(checked_cells == 3**m, "incomplete set of assignments")
    qa, prefix = optimize(terminal_a, m, budget)
    qb, _ = optimize(terminal_b, m, budget)
    va, vb = max(qa), max(qb)
    require(va != vb, "equal optimal counts")
    require(all(x < va or y < vb for x, y in zip(qa, qb, strict=True)), "common optimum")
    result = {
        "k": k,
        "width": m,
        "budget": budget,
        "rows": n,
        "batches": 1 << m,
        "assignments": checked_cells,
        "different_budget_laws": different,
        "fixed": fixed,
        "A": qa,
        "B": qb,
    }
    if k == 3:
        require(prefix == [4, 2] and va == 6 and qb[3] == vb == 5, "seed prefix")
        result["A_after_e_then_4_or_3"] = prefix
    return result
