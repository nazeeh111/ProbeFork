"""Post hoc decomposition of missed public identifications by decision depth."""

from functools import cache
import gzip
import json

import numpy as np

from .compare import OUT
from .copies import COPIES, SOURCE, canonical
from .search import require, roster


def regret(columns, e, tree):
    """Conditional opportunity losses sum to total regret on this tree."""
    @cache
    def grade(s):
        return s.bit_count() if ((s & 65535) | (s >> 16)).bit_count() == 1 else 0

    @cache
    def children(s, j):
        t = s & columns[j]
        return s ^ t, t

    @cache
    def value(s, h):
        best = grade(s)
        if h:
            for j in range(7):
                no, yes = children(s, j)
                if no and yes:
                    best = max(best, value(no, h-1)+value(yes, h-1))
        return best

    def visit(s, h, at):
        if not h:
            return grade(s)
        j = tree[at]
        if j < 0:
            require(value(s, h) == grade(s), "early stop left potential")
            return grade(s)
        no, yes = children(s, j)
        gap = value(s, h)-value(no, h-1)-value(yes, h-1)
        delta[3-h] += gap
        # This special comparison is available before buying e. Require
        # both copies of each name, n >= 3, and a genuine ordinary singleton.
        if h == 1 and s >> 16 == (s & 65535) and s.bit_count() >= 6:
            if (min(part.bit_count() for part in children(s, e)) == 1 and
                    any(min(p.bit_count() for p in children(s, a)) == 2
                        for a in range(7) if a != e)):
                delta[3] += 1
                if j == e:
                    require(gap == 1, "unexpected cost of a one-world cut")
                    delta[4] += 1
        return visit(no, h-1, 2*at+1)+visit(yes, h-1, 2*at+2)

    delta = [0]*5
    start = (1 << 32)-1
    wins = visit(start, 3, 0)
    require(sum(delta[:3]) == value(start, 3)-wins, "non-telescoping loss")
    return np.array([wins, *delta], dtype=np.int64)


def compute():
    heads, _ = roster()
    paths, labels = [], []
    for d in COPIES:
        with np.load(OUT/f"labels-{d}.npz", allow_pickle=False) as file:
            paths.append(file["actions"].astype(int))
            labels.append(file["roster"].tolist())
    require(all(r == labels[0] for r in labels), "policy order")
    scores = np.zeros((len(COPIES), len(heads), 6), dtype=np.int64)
    example = None
    with gzip.open(SOURCE, "rt") as stream:
        for i, line in enumerate(stream):
            item = json.loads(line)
            for side, key in enumerate(("y", "z")):
                block = tuple(tuple(item["columns"][a]) for a in ("x", key))
                columns = canonical(block)
                e, = [j for j, (a, b) in enumerate(zip(*block, strict=True)) if a != b]
                cached = {}
                for code, arr in enumerate(paths):
                    for j, tree in enumerate(arr[2*i+side].tolist()):
                        label = tuple(tree)
                        if label not in cached:
                            cached[label] = regret(columns, e, label)
                        scores[code, j] += cached[label]
                if item["id"] == "aperture-00006" and side == 0:
                    remaining = 65535 & ~columns[1] & ~columns[4]
                    require(e == 0 and remaining == sum(1 << i for i in (6, 8, 11)), "names")
                    live = remaining | (remaining << 16)
                    cuts = {t: min((live & x).bit_count(), (live & ~x).bit_count())
                            for t, x in enumerate(columns)}
                    require(cuts[0] == 1 and {i for i, z in cuts.items() if z == 2} == {2, 3, 5},
                            "available comparisons")
                    head = heads[0]
                    require(head.label == "plan-26001", "first head")
                    margins = []
                    for d in COPIES:
                        ordinary = head.terminal(2*d, 1)+head.terminal(4*d, 2)
                        one = head.terminal(d, 1)+head.terminal(5*d, 3)
                        margins.append(round(ordinary-one, 7))
                    require([x > 0 for x in margins] == [True, False, False, True], "ordering")
                    example = dict(id=item["id"], arm="A", after=[[1, 0], [4, 0]],
                                   head=head.label, ordinary_minus_change=margins)
    rows = {}
    for method in ("plan", "sample", "hand"):
        members = [i for i, v in enumerate(labels[0]) if v.split("-")[0] == method]
        result = scores[:, members].sum(axis=1)
        require(np.all(result[:, :4].sum(1) == 7347*len(members)), "aggregate decomposition")
        rows[method] = result.tolist()
    require(example is not None, "missing witness")
    return dict(copies=COPIES,
                fields=["wins", "first", "second", "last", "opportunities", "one_world"],
                methods=rows, witness=example)


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, indent=2))
