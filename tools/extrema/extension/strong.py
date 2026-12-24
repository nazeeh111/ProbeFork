"""A tighter construction with 2^k + 2k + 4 rows for both criteria."""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import verify
from star import fixed, solve
from verify import Oracle, panel


def rows(q, theta):
    assert q >= 5 and theta in (0, 1)
    u = 1 << q
    v = u << 1
    here = [x for x in range(1 << q) if x.bit_count() % 2 == theta]
    here.extend(x | c for x in (0, 13) for c in (u, v))
    both = [2] + [2 + (1 << i) for i in range(q) if i != 1]
    both.append(31)
    both.extend(
        1 + x
        for x in [i << 2 for i in range(1, 1 << (q - 2)) if i != 3 and i.bit_count() % 2 == 0][
            : q - 3
        ]
    )
    here.extend(x | u | v for x in both)
    assert len(here) == len(set(here)) == (1 << (q - 1)) + 2 * q + 2
    return tuple(here)


def path(row, q):
    # Zero-based probes. Read x1. On zero, scan x3,...,xq until first one.
    u, v = q, q + 1
    probes = [0]
    if row & 1:
        probes.extend((v, *range(2, q)))
    else:
        for i in range(2, q):
            probes.append(i)
            if (row >> i) & 1:
                probes.append(u)
                if not ((row >> u) & 1):
                    # Remaining regular coordinates are x2 and x_(i+2),...,xq.
                    # Leave x2 unmeasured and infer it from parity.
                    probes.extend(range(i + 1, q))
                break
        else:
            probes.append(1)
    assert len(set(probes)) == len(probes) <= q
    return tuple((i, (row >> i) & 1) for i in probes)


def check(q):
    pair = [rows(q, t) for t in (0, 1)]
    for t, words in enumerate(pair):
        routes, policy = Counter(), {}
        for w in words:
            seq = path(w, q)
            for j, (probe, _) in enumerate(seq):
                assert policy.setdefault(seq[:j], probe) == probe
            assert policy.setdefault(seq, None) is None
            routes[seq] += 1
        assert sorted(v for v in routes.values() if v > 1) == ([2, 3] if t == 0 else [2, 2, 2])
        fixed_mask = (1 << (q + 1)) | ((1 << q) - 2)
        fixed_leaf = Counter(w & fixed_mask for w in words)
        assert sorted(v for v in fixed_leaf.values() if v > 1) == [2, 2, 2]
    n = len(pair[0])
    if q <= 9:
        direct = []
        verify(q, *pair, changed=8)
        for t, words in enumerate(pair):
            direct.append(solve(words, q))
            assert max(direct[-1]) == n - 5 - t
            assert fixed(words, q) == n - 6
        print("k", q - 1, "N", n, "forced", direct, "fixed", n - 6, flush=True)
    else:
        print("k", q - 1, "N", n, "policy and fixed subset replayed", flush=True)
    if q <= 8:
        a, b = (panel(words, q) for words in pair)
        assert a.columns[:-1] == b.columns[:-1]
        assert len(type(a)(n, a.columns[:-1]).blocks) < n
        for t, table in enumerate((a, b)):
            oracle = Oracle(table)
            assert len(table.blocks) == n and oracle.fixed(q)[0] == n - 6
            assert oracle.value(q).solved == n - 5 - t
            expected = (*direct[t][:3], *direct[t][4:], direct[t][3])
            assert tuple(v.solved for v in oracle.q(q)) == expected
        print("Oracle and alignment passed", flush=True)


if __name__ == "__main__":
    for q in range(5, 14):
        check(q)
