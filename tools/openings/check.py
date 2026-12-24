"""Independent direct optimization, native Oracle, and constructive policy replay."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from probefork.openings import Layout, layout, pair, parity, regret, scores
from probefork import Oracle, Table


def check_pair(k, rows):
    a, b = rows
    n = scores(k)[0]
    assert len(a) == len(b) == n
    for w in rows:
        assert len(set(w)) == n
        assert min(w) >= 0 and max(w) < 1 << (k + 3)
    assert all(x >> 1 == y >> 1 for x, y in zip(a, b))
    assert sum(x != y for x, y in zip(a, b)) == 1 << k
    assert len({x >> 1 for x in a}) < n


def native(k, rows):
    m = k + 3
    n = len(rows[0])
    for mask in range(1 << m):
        a, b = (Counter(w & mask for w in words) for words in rows)
        if mask.bit_count() <= k or not (mask & 1):
            assert a == b
        assert sorted(a.values()) == sorted(b.values())
    losses = []
    fixed = set()
    for words in rows:
        cols = tuple(
            sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(m)
        )
        table = Table(n, cols)
        assert len(table.blocks) == n
        oracle = Oracle(table)
        losses.append(tuple(n - v.solved for v in oracle.q(k + 1)))
        fixed.add(n - oracle.fixed(k + 1)[0])
    assert len(fixed) == 1
    return fixed.pop(), *losses


def direct(path, k, rows):
    m = k + 3
    n = len(rows[0])
    line = " ".join(map(str, (k, 0, n, *rows[0], *rows[1]))) + "\n"
    run = subprocess.run([path], input=line, text=True, stdout=subprocess.PIPE, check=True)
    data = tuple(map(int, run.stdout.split()))
    assert data[:2] == (k, n) and len(data) == 3 + 2 * m
    if k<=12:
        expected=(HERE/"direct.txt").read_text().splitlines()[k-2]
        assert data==tuple(map(int,expected.split())), (k,"inconsistent raw solver output")
    return data[2], data[3 : 3 + m], data[3 + m :]


def check_values(k, vals):
    n, best, d = scores(k)
    fixed, a, b = vals
    for t, v in enumerate((a, b)):
        assert min(v) == best and v.count(best) == 1 and v[1 - t] == best
        assert v[t] == best + d
    assert fixed > best
    assert min(x + y for x, y in zip(a, b)) - 2 * best == d
    assert regret(k) == Fraction(d, 2 * n) >= Fraction(1, 44 * k)
    print(f"k={k} N={n} fixed_loss={fixed} A={a} B={b} D={d} R={regret(k)}", flush=True)


def check_graph(k: int, design: Layout):
    r = k - 1
    _, _, c = scores(k)
    assert len(design.centers) == c
    neighborhoods = set()
    for center in design.centers:
        for w in [center] + [center ^ (1 << i) for i in range(r)]:
            assert w not in neighborhoods
            neighborhoods.add(w)
    assert sum(parity(x) for x in design.centers) == c // 2
    counts = Counter()
    sites = set()
    for side, base, j in design.edges:
        for z in (base, base ^ (1 << j)):
            assert z not in design.centers
            assert (side, z) not in sites
            sites.add((side, z))
        counts[j] += 1
    assert len(sites) == 1 << (r - 2)
    assert all(counts[j] >= c // 2 for j in range(r))
    remaining = sites.copy()
    while remaining:
        stack = [remaining.pop()]
        degrees = []
        while stack:
            side, z = stack.pop()
            neighbors = {(side, z ^ (1 << i)) for i in range(r)} & sites
            degrees.append(len(neighbors))
            stack.extend(neighbors & remaining)
            remaining.difference_update(neighbors)
        assert sorted(degrees) == [1, 1, 2, 2]


@cache
def last_probe(t, root, bit, odd):
    # Miniature core at one center, retaining only x,y,u,v in bits 0..3.
    first = 2 if odd else 1
    rows = [first + 4 * f for f in (1, 2, 3)]
    rows += [(3 ^ first) + 4 * f for f in (1, 3)]
    rows.append(15)
    rows.extend(w for w in range(4) if parity(w) == t ^ odd)
    live = [w for w in rows if (w >> root) & 1 == bit]

    def gain(i):
        counts = Counter((w >> i) & 1 for w in live)
        return sum(x == 1 for x in counts.values())

    return max((1 - root, 2, 3), key=gain)


def replay(k, design, words, t, root):
    q = k + 1
    r = k - 1
    zmask = (1 << r) - 1
    centers = set(design.centers)
    marker_masks = [sum(1 << i for i in block) for block in design.blocks]
    actions = {}
    leaves = Counter()
    for w in words:
        bit = (w >> root) & 1
        z = (w >> 2) & zmask
        marker = z & marker_masks[bit]
        path = [root] + [i + 2 for i in design.blocks[bit]]
        payload = design.blocks[1 - bit]
        triple = design.directions.get((bit, marker))
        if triple is None:
            path.extend(i + 2 for i in payload)
            last = last_probe(t, root, bit, parity(z)) if z in centers else 2
            path.append(last if last < 2 else last + r)
        else:
            a, b, s = triple
            path.extend((q, 1 - root))
            if (w >> q) & 1 and (w >> (1 - root)) & 1 != bit:
                # c-neighbors from a center with the marker's first bit toggled.
                path.extend(i + 2 for i in payload[1:])
            else:
                path.append(s + 2)
                direction = b if (z >> s) & 1 else a
                skip = direction
                if (w >> q) & 1:
                    skip = next(i for i in payload if i not in (s, direction))
                path.extend(i + 2 for i in payload if i not in (s, skip))
        assert len(path) == len(set(path)) == q and all(0 <= i < q + 2 for i in path)
        mask = 0
        for j in path:
            state = (mask, w & mask)
            assert actions.setdefault(state, j) == j
            mask |= 1 << j
        leaves[mask, w & mask] += 1
    return sum(size for size in leaves.values() if size > 1)


def main():
    if not __debug__:
        raise RuntimeError("run the checks with Python assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--through", type=int, default=7, help="full optimization cutoff")
    parser.add_argument("--oracle", type=int, default=7, help="native Oracle cutoff")
    parser.add_argument("--replay", type=int, default=13, help="constructive tree cutoff")
    args = parser.parse_args()
    if not (2 <= args.oracle <= args.through <= 13):
        parser.error("use 2 <= oracle <= through <= 13")
    if args.through > args.oracle and args.direct is None:
        parser.error("pass --direct ./direct to exceed the Oracle cutoff")
    for k in range(2, max(args.through, args.replay) + 1):
        design = layout(k) if k >= 4 else None
        rows = pair(k, design)
        check_pair(k, rows)
        if k <= args.through:
            a = native(k, rows) if k <= args.oracle else None
            b = direct(args.direct.resolve(), k, rows) if args.direct else None
            if a and b:
                assert a == b
            check_values(k, a or b)
        if 7 <= k <= args.replay:
            check_graph(k, design)
            n, best, d = scores(k)
            for t in (0, 1):
                for root in (0, 1):
                    assert replay(k, design, rows[t], t, root) == best + d * (t == root)
            print(f"  replay k={k} N={n} centers={d} edges={len(design.edges)} passed", flush=True)
    for k in range(7, 10001):
        assert Fraction(1, 44 * k) <= regret(k) <= Fraction(2, k + 3)
    print("All checks passed.")


if __name__ == "__main__":
    main()
