"""Depth three with four aligned names under the matched-family conditions."""

from collections import defaultdict

from probefork import Family, Table
from probefork.realize import realize
from tools.unknowncheck.reader import frontier

MASKS = (84, 88, 160, 144, 202, 58, 240)


def replay(records, assisted):
    leaves = defaultdict(list)
    choices = {}
    for i in range(8):
        for side in range(2):
            hist = []

            def read(j):
                assert choices.setdefault(tuple(hist), j) == j
                assert j not in dict(hist)
                hist.append((j, records[side][i][j]))
                return hist[-1][1]

            if assisted:
                sign = read(4)
                read(1-sign if read(sign) else 2)
            elif read(0):
                if read(1):
                    read(3)
            else:
                read(3 if read(2) else 4)
            assert len(hist) <= 3
            leaves[tuple(hist)].append((i, side))
    aided = sum(sum(sum(t == s for _, t in group) == 1 for s in (0, 1))
                for group in leaves.values())
    public = sum(len(group) for group in leaves.values() if len({i for i, _ in group}) == 1)
    return public, aided, sum(len(history)*len(group) for history, group in leaves.items())


def run():
    records = tuple(Table(8, (*MASKS[:4], v)).rows() for v in MASKS[4:])
    words = [[sum(x << j for j, x in enumerate(row)) for row in t] for t in records[:2]]
    optima = frontier(words, 5, 3)
    assert optima == ((12, 12, 46), (8, 16, 48))
    assert optima == tuple(replay(records, assisted) for assisted in (False, True))
    for device in ("circuit", "grating"):
        original = realize(Table(8, MASKS), device)
        copy = Family.from_dict(original.as_dict())
        copy.check()
        assert tuple(p.compile().rows() for p in (copy.left, copy.right, copy.control)) == records
    print("Verified depth-three frontier (public, assisted, purchases)", optima)


if __name__ == "__main__":
    run()
