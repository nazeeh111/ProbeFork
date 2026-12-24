"""Independent reconstruction of the twenty-six-row order-four witnesses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from refine import verify
from star import fixed, solve
from verify import Oracle, Table


def check(p, q, background):
    words = []
    tables = []
    for theta in (0, 1):
        residual = [
            x | ((0 if p < 0 else (x >> p) & 1) << 5) | (((x >> q) & 1) << 6)
            for x in range(32)
            if x.bit_count() % 2 == theta
        ]
        w = sorted([*residual, *background], key=lambda x: (x >> 1, x & 1))
        assert len(set(w)) == len(w) == 26
        words.append(w)
        cols = tuple(
            sum(((u >> j) & 1) << i for i, u in enumerate(w)) for j in (1, 2, 3, 4, 5, 6, 0)
        )
        t = Table(len(w), cols)
        assert len(t.blocks) == 26 and len(Table(26, cols[:-1]).blocks) < 26
        tables.append(t)
        direct = solve(w, 5)
        oracle = Oracle(t)
        assert tuple(direct[1:] + direct[:1]) == tuple(v.solved for v in oracle.q(5))
        if p == 2:
            assert direct == [23 - theta, 23 - theta, 19, 23 - theta, 22, 22, 22]
        assert max(direct) == 23 - theta
        assert fixed(w, 5) == oracle.fixed(5)[0] == (22 if p == 2 else 20)
        print(
            "layout",
            p,
            q,
            "theta",
            theta,
            "rows",
            w,
            "columns",
            cols,
            "forced",
            direct,
            "fixed",
            fixed(w, 5),
        )
    assert tables[0].columns[:-1] == tables[1].columns[:-1]
    verify(5, *words, changed=1)


if __name__ == "__main__":
    check(-1, 2, [32, 96, 33, 97, 34, 98, 108, 12, 80, 52])
    check(2, 2, [32, 64, 33, 65, 34, 66, 76, 44, 112, 20])
