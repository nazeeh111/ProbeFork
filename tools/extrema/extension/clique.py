"""Near-minimal all-order certification construction using two triples."""

import sys
from collections import Counter
from itertools import combinations
from math import isqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import verify
from star import fixed, solve
from verify import Oracle, panel


def rows(q, theta):
    r = (isqrt(8 * q + 1) - 1) // 2
    s = q - r
    assert q >= 6 and s >= 3
    extra = s - r * (r - 1) // 2
    assert 0 <= extra <= r
    # The first s regular bits form J, the remaining r bits form I.
    words = [x for x in range(1 << q) if x.bit_count() % 2 == theta]
    for center in (0, 7):
        words.extend(center | (c << q) for c in (1, 2, 3))
    locations = [1 << i for i in range(s)]
    locations += [(1 << i) | (1 << j) for i, j in combinations(range(s, q), 2)]
    locations += [1 | (1 << (s + i)) for i in range(extra)]
    words.extend(x | (3 << q) for x in locations)
    assert len(words) == len(set(words)) == (1 << (q - 1)) + 2 * s + 6
    return tuple(words)


def plan(w, q):
    r = (isqrt(8 * q + 1) - 1) // 2
    s = q - r
    u, v = q, q + 1
    tests = [0]
    if w & 1:
        tests.extend([1, u])
        if w & (1 << u):
            if w & 2:
                tests.append(v)
            else:
                tests.extend(range(s, q))
        else:
            tests.extend(range(3, q))
    else:
        # Ask the J bits first. A hit isolates a single added 11 row.
        for j in range(1, s):
            tests.append(j)
            if w & (1 << j):
                tests.append(u)
                if not w & (1 << u):
                    tests.extend(range(j + 1, q - 1))
                break
        else:
            # Two-element I rows become unit vectors on the first hit.
            for j in range(s, q - 1):
                tests.append(j)
                if w & (1 << j):
                    tests.append(u)
                    tests.extend(range(j + 1, q - 1))
                    break
            else:
                tests.append(q - 1)
    assert len(tests) == len(set(tests)) <= q
    return tuple((j, (w >> j) & 1) for j in tests)


if __name__ == "__main__":
    for q in range(6, 15):
        a, b = (rows(q, t) for t in (0, 1))
        for t, words in enumerate((a, b)):
            nodes, leaves = {}, Counter()
            for w in words:
                path = plan(w, q)
                for i, (j, _) in enumerate(path):
                    assert nodes.setdefault(path[:i], j) == j
                assert nodes.setdefault(path, None) is None
                leaves[path] += 1
            losses = sorted(s for s in leaves.values() if s > 1)
            assert losses == ([2, 4] if t == 0 else [2, 3]), (q, t, losses)
        if q <= 9:
            verify(q, a, b, 1)
            x, y = solve(a, q), solve(b, q)
            assert max(x) == len(a) - 6 and max(y) == len(b) - 5
            print("k", q - 1, "N", len(a), "forced", x, y, "fixed", fixed(a, q), flush=True)
        else:
            print("k", q - 1, "N", len(a), "strategy replay passed", flush=True)
        if q <= 8:
            # Exchange columns 1 and 4 so panel() puts the designated new one last.
            def reorder(words):
                return tuple(w ^ (9 if (w ^ (w >> 3)) & 1 else 0) for w in words)

            pa, pb = (panel(reorder(w), q) for w in (a, b))
            assert pa.columns[:-1] == pb.columns[:-1]
            assert len(type(pa)(pa.n, pa.columns[:-1]).blocks) < pa.n
            for t, table in enumerate((pa, pb)):
                assert len(table.blocks) == table.n
                assert Oracle(table).value(q).solved == table.n - 6 + t
            print("Oracle and alignment passed", flush=True)
