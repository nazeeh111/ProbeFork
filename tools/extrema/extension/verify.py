"""Replay the constructive policies and cross-check actual table oracles."""

import sys
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parents[2]))
from star import match, star

from probefork import Oracle, Table


def policy(row, q):
    """Actual transcript of the adaptive strategy. Coordinates are zero-based."""
    u, v = q, q + 1
    probes = [0]
    if row & 1:
        probes.extend([v, *range(2, q)])
    else:
        probes.append(1)
        if row & 2:
            probes.append(u)
            probes.extend([3] if row & (1 << u) else range(2, q - 1))
        else:
            for i in range(2, q):
                probes.append(i)
                if i < q - 1 and (row >> i) & 1:
                    probes.append(u)
                    if not row & (1 << u):
                        probes.extend(range(i + 1, q - 1))
                    break
    assert len(probes) <= q and len(set(probes)) == len(probes)
    return tuple((j, row >> j & 1) for j in probes)


def replay(words, q, theta):
    actions = {}
    counts = Counter()
    for row in words:
        path = policy(row, q)
        for i, (j, _) in enumerate(path):
            assert actions.setdefault(path[:i], j) == j
        assert actions.setdefault(path, None) is None
        counts[path] += 1
    lost = sorted(size for size in counts.values() if size > 1)
    assert lost == ([2, 3] if theta == 0 else [2, 2, 2]), lost
    # The fixed q-test set is v and x_2 through x_q.
    mask = (1 << (q + 1)) | ((1 << q) - 2)
    assert sorted(s for s in Counter(w & mask for w in words).values() if s > 1) == [2, 2, 2]


def panel(words, q):
    order = sorted(words, key=lambda w: (w & ~8, w & 8))
    indices = [j for j in range(q + 2) if j != 3] + [3]
    cols = tuple(sum(((w >> j) & 1) << i for i, w in enumerate(order)) for j in indices)
    return Table(len(words), cols)


if __name__ == "__main__":
    for q in range(5, 14):
        a, b = (star(q, t) for t in (0, 1))
        replay(a, q, 0)
        replay(b, q, 1)
        if q <= 8:
            match(a, b, q)
            x, y = panel(a, q), panel(b, q)
            assert x.columns[:-1] == y.columns[:-1]
            assert len(Table(x.n, x.columns[:-1]).blocks) < x.n
            for t, loss in ((x, 5), (y, 6)):
                p = Oracle(t)
                assert len(t.blocks) == t.n
                assert p.value(q).solved == t.n - loss
                assert p.fixed(q)[0] == t.n - 6
        suffix = " and Oracle matched" if q <= 8 else ""
        print(f"k {q - 1} rows {len(a)} policy replay passed{suffix}", flush=True)
