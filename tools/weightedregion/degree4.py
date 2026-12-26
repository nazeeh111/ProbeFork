"""Check the new quartic witness on every local X and symmetric Y projection.

All observations refer to an ordered subset i,j,s,t of payload coordinates,
or aliases thereof. Each X has n names on each of two arms with two
weighted classes per arm; tests never split both arms. In particular
n need not equal the Y population W+3. The signed differences on i,j
are d and -d. This check is independent of the global prefix tree.
"""

from collections import Counter
from itertools import product


def witness(rows, W, yellow):
    # Heavy-positive side positive, opposite side negative. Rows:
    # (signed multiplicity,i,j,s,t). At X multiply all signs by the
    # parity correction already, renaming the arm labels if necessary.
    def q(*patterns):
        return sum(r[0] for r in rows if all(r[abs(k)] == (k > 0) for k in patterns))

    d = W - 2
    assert q(1) == d and q(2) == -d and q() == 0
    v, z, ell, L = q(1, 3), q(1, 4), q(3), q(4)
    v2 = -q(2, 4)
    u, w, j = q(-1, 4), q(-1, 2, 4), q(-1, 2)
    if yellow:
        assert v == v2 == -1 and w == 1 and 0 <= u <= 2 and j == -d
    else:
        assert v in (0, d, ell, ell + d)
        assert v2 in (0, d, -L, -L + d)
    if max(abs(ell), abs(L)) > d:
        # In this case no X can have n=d. One of the i rows in an X
        # cell is a singleton, which kills P0 or P1.
        P0 = (u * (-d - u)) if u == 1 else -d * w - j * u
        a = v * (d - v) * P0
        key = "large"
    elif ell != -1:
        a = v * (v - d) * (v - ell) * (v - ell - d)
        key = "root"
    elif L != 1:
        a = v2 * (v2 - d) * (v2 + L) * (v2 + L - d)
        key = "root-reversed"
    else:
        assert (ell, L) == (-1, 1)
        if yellow:
            assert z == 1 - u and z <= 0
        else:
            assert v in (0, -1, d - 1, d)
            if v == -1:
                assert z in (1, d + 1)
            if v == d:
                assert z in (0, d)
        # H=(d-v)/(d+1) clearing the fixed denominator.
        h = (d + 1) * z - (d - v)
        a = v * (v - d + 1) * h * (h - d * (d + 1))
        key = "interpolate"
    assert bool(a) == yellow, (W, rows, (v, z, ell, L), (u, w, j), key)
    if not yellow and key == "large":
        # Choice for P0 must be made at the fixed Y cell, not at this X.
        # Verify both possible polynomials vanish here.
        assert v * (d - v) * u * (-d - u) == v * (d - v) * (-d * w - j * u) == 0
    return key


def check_y(W):
    # The s axis separates the two negative unit rows at 10 and vanishes
    # on the 10 heavy. Analogously t splits 01 on the positive side.
    counts = Counter()
    for b in product((0, 1), repeat=10):
        rows = [
            (W, 1, 0, 0, b[0]),
            (1, 0, 1, b[1], 0),
            (1, 0, 1, b[2], 1),
            (1, 0, 0, b[3], b[4]),
            (-W, 0, 1, b[5], 0),
            (-1, 1, 0, 0, b[6]),
            (-1, 1, 0, 1, b[7]),
            (-1, 0, 0, b[8], b[9]),
        ]
        counts[witness(rows, W, True)] += 1
    return dict(counts)


def check_x(W):
    d = W - 2
    counts = Counter()
    possible = [b for b in product((0, 1), repeat=4) if b[0] == b[1] or b[2] == b[3]]
    for n in range(2, 2 * W + 1):
        for x, y in product(range(max(1, n - W), min(n - 1, W) + 1), repeat=2):
            weights = (x, n - x, -y, y - n)
            matching = [b for b in possible if sum(z * b[j] for j, z in enumerate(weights)) == d]
            if not matching:
                continue
            opposite = [tuple(1 - i for i in b) for b in matching]
            for i, j, s, t in product(matching, opposite, possible, possible):
                rows = list(zip(weights, i, j, s, t))
                counts[witness(rows, W, False)] += 1
    return dict(counts)


def main():
    return {w: {"X": check_x(w), "Y": check_y(w)} for w in (4, 5, 6, 7, 8, 11)}
