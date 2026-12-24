"""Two pairs for which *every* fixed subset has identical cell sizes.

The finite seed for the hierarchy has 16 candidates. A second example with
ten candidates isolates a variation in the value of adaptivity itself.
The physical mechanisms below were constructed to realize these matrices.
"""

from __future__ import annotations

from .core import Table
from .generate import Family

# Bit i is the response under row i. Four ordinary tests followed by
# the two alternative readings and one resolution-preserving control.
COLUMNS = {
    10: (346, 57, 981, 666, 195, 780, 326),
    16: (28426, 46940, 65200, 634, 7305, 57478, 63),
}


def _pack(plain, sensors):
    base = dict(plain, probes=sensors[:4], invert=[0] * 4)
    return Family.from_dict(
        dict(
            base=base,
            slot=4,
            arms={
                arm: [sensor, 0]
                for arm, sensor in zip(("left", "right", "control"), sensors[4:], strict=True)
            },
        )
    )


def parity_circuit(n: int = 16) -> Family:
    """n enabled buffers drive a parity checker. Exactly one is stuck low.

    The last primary pin carries the expected healthy parity. The XOR
    syndrome at the output then equals bit i of the stimulus when buffer i
    has failed. These examples demonstrate realizability, not natural yield.
    """
    cols = COLUMNS[n]
    width = n + 2
    gates = [["and", i, n] for i in range(n)]
    node = width
    for j in range(width + 1, width + n):
        gates.append(["xor", node, j])
        node = width + len(gates) - 1
    gates.append(["xor", node, n + 1])
    out = width + len(gates) - 1
    sensors = [dict(wire=out, vector=c | (1 << n) | ((c.bit_count() & 1) << (n + 1))) for c in cols]
    return _pack(
        dict(
            domain="circuit",
            apparatus=dict(inputs=width, gates=gates, out=out),
            hypotheses=[dict(site=width + i, stuck=0) for i in range(n)],
        ),
        sensors,
    )


def diffraction(n: int = 16) -> Family:
    """Mounted equal-area masks. Change only the final reference phase."""
    if n == 16:
        sites = [
            [[-2, -1, 1], [-2, 2, 1], [-1, -1, 1], [-1, 2, 1], [0, -1, 1], [0, 2, 1], [2, 0, 1]],
            [[-2, 0, 1], [-1, 2, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1], [2, -1, 1], [2, 1, 1]],
            [[-2, -1, 1], [-1, 0, 1], [-1, 1, 1], [-1, 2, 1], [1, 0, 1], [2, 0, 1], [2, 1, 1]],
            [[-2, -1, 1], [-2, 1, 1], [-1, -1, 1], [0, 0, 1], [1, -1, 1], [1, 1, 1], [2, 0, 1]],
            [[-2, -1, 1], [0, -1, 1], [0, 1, 1], [1, 1, 1], [2, -1, 1], [2, 0, 1], [2, 1, 1]],
            [[-1, -1, 1], [0, 1, 1], [1, -1, 1], [1, 0, 1], [1, 1, 1], [2, -1, 1], [2, 1, 1]],
            [[-2, -2, 1], [-2, -1, 1], [-2, 1, 1], [0, -1, 1], [1, 0, 1], [2, 1, 1], [2, 2, 1]],
            [[-1, 2, 1], [0, 2, 1], [1, -2, 1], [1, -1, 1], [1, 0, 1], [1, 2, 1], [2, 2, 1]],
            [[-2, -2, 1], [-2, 2, 1], [0, 0, 1], [0, 1, 1], [2, -2, 1], [2, -1, 1], [2, 0, 1]],
            [[-2, -2, 1], [-2, 0, 1], [0, -2, 1], [1, 0, 1], [2, -2, 1], [2, 0, 1], [2, 2, 1]],
            [[-2, 2, 1], [-1, -2, 1], [-1, -1, 1], [-1, 0, 1], [0, 0, 1], [2, -2, 1], [2, 0, 1]],
            [[-2, 0, 1], [-2, 2, 1], [-1, -2, 1], [1, 0, 1], [1, 2, 1], [2, -2, 1], [2, -1, 1]],
            [[-2, -1, 1], [-1, -2, 1], [-1, 0, 1], [1, 0, 1], [1, 2, 1], [2, -2, 1], [2, 0, 1]],
        ]
        sensors = [
            {"u": 1, "v": 2, "cut": 4, "ref": [0, 0]},
            {"u": 2, "v": 2, "cut": 4, "ref": [0, 0]},
            {"u": 0, "v": 2, "cut": 9, "ref": [0, 0]},
            {"u": 2, "v": 1, "cut": 4, "ref": [0, 0]},
            {"u": 0, "v": 1, "cut": 5, "ref": [0, 2]},
            {"u": 0, "v": 1, "cut": 5, "ref": [0, -2]},
            {"u": 0, "v": 1, "cut": 5, "ref": [2, 0]},
        ]
        pairs = 3
    elif n == 10:
        sites = [
            [[-2, -1, 1], [-2, 2, 1], [-1, -1, 1], [0, 0, 1], [2, -2, 1], [2, 0, 1]],
            [[-2, 0, 1], [-1, -2, 1], [-1, -1, 1], [-1, 0, 1], [1, 2, 1], [2, 0, 1]],
            [[-2, 1, 1], [1, -2, 1], [1, 0, 1], [1, 1, 1], [2, -1, 1], [2, 0, 1]],
            [[-2, -1, 1], [-2, 1, 1], [-1, -2, 1], [-1, -1, 1], [0, 1, 1], [2, 1, 1]],
            [[-2, -2, 1], [-2, 0, 1], [-2, 2, 1], [-1, 0, 1], [0, 2, 1], [2, -2, 1]],
            [[-2, -1, 1], [-2, 1, 1], [-1, 0, 1], [-1, 2, 1], [0, -1, 1], [0, 1, 1]],
            [[-2, -2, 1], [-2, -1, 1], [-2, 0, 1], [-1, 0, 1], [1, 0, 1], [1, 2, 1]],
            [[-2, -1, 1], [-2, 1, 1], [-1, -1, 1], [1, -1, 1], [1, 2, 1], [2, 0, 1]],
        ]
        sensors = [
            {"u": 0, "v": 2, "ref": [0, 0], "cut": 4},
            {"u": 2, "v": 2, "ref": [0, 0], "cut": 6},
            {"u": 1, "v": 0, "ref": [0, 0], "cut": 8},
            {"u": 2, "v": 1, "ref": [0, 0], "cut": 2},
            {"u": 0, "v": 1, "ref": [0, 2], "cut": 8},
            {"u": 0, "v": 1, "ref": [0, -2], "cut": 8},
            {"u": 0, "v": 1, "cut": 8, "ref": [2, 0]},
        ]
        pairs = 2
    else:
        raise ValueError("the physical witnesses have 10 or 16 rows")
    for mask in sites[-pairs:]:
        sites.append(sorted([[-x, -y, w] for x, y, w in mask]))
    return _pack(
        dict(
            domain="optics",
            apparatus=dict(radius=2, period=4),
            hypotheses=[dict(sites=mask) for mask in sites],
        ),
        sensors,
    )


def lift(k: int, n: int = 16) -> tuple[Table, Table]:
    """Expand the construction for small k. Budget k+1 retains the seed gap."""
    if type(k) is not int or not 2 <= k <= 12:
        raise ValueError("explicit expansion supports orders 2 through 12")
    d = k - 2
    count = 1 << d
    cols = COLUMNS[n]
    repeat = sum(1 << (n * r) for r in range(count))
    old = tuple(c * repeat for c in cols[:4])
    masks = tuple(
        sum(((1 << n) - 1) << (n * r) for r in range(count) if r >> i & 1) for i in range(d)
    )
    parity = sum(((1 << n) - 1) << (n * r) for r in range(count) if r.bit_count() & 1)
    a, b = (Table(n * count, (*old, *masks, c * repeat ^ parity)) for c in cols[4:6])
    return a, b
