"""A synthetic parity circuit where an exact sign gives suboptimal smooth decisions.

Constructed after the independent replay, this uses no training or comparison data.
Only this optional witness imports ProbeFork to execute the circuit and family checks.
"""

import numpy as np

from probefork.placement import Placement
from tools.unknownreplay.grid import NEXT, Grid

from . import require
from .enclose import SCALE, lower
from .policy import bounds, encapsulate, scores, solve
from .rules import optimal

ORDINARY = (27900, 27891, 24320, 1011, 828, 3120)
X, Y, Z, CONTROL = 12469, 49337, 49334, 4159
HAND = (3, 1, -2)


def circuit():
    """Enable 16 channels together. One AND output is stuck at zero."""
    gates = [["and", i, 16] for i in range(16)]
    tap = 17
    for wire in range(18, 33):
        gates.append(["xor", tap, wire])
        tap = 16 + len(gates)
    gates.append(["xor", tap, 16])
    out = tap + 1

    def probe(mask, wire):
        # With enable high, a missing bit toggles parity iff its channel is high.
        return dict(wire=wire, vector=65536 + mask)

    base = dict(
        domain="circuit",
        apparatus=dict(inputs=17, gates=gates, out=out),
        hypotheses=[dict(site=i, stuck=0) for i in range(17, 33)],
        probes=[probe(mask, out) for mask in ORDINARY],
        invert=[(mask.bit_count() + 1) % 2 for mask in ORDINARY],
    )

    def extra(mask):
        return [probe(mask, tap), mask.bit_count() % 2]

    arms = dict(left=extra(X), right=extra(Y), control=extra(CONTROL))
    return Placement.from_dict(dict(base=base, arms=arms, alternative=extra(Z), slot=6))


def leaves(grid, choices, opening):
    """Terminal (worlds, names) cells on A with the given opening and lowest index on ties."""

    def visit(state):
        options = int(choices[state]) if state < len(choices) else 0
        if options:
            action = (options & -options).bit_length() - 1
            for child in NEXT[state, action]:
                yield from visit(child)
        else:
            yield int(grid.w[0, state]), int(grid.specimens[0, state])

    return sorted(pair for branch in NEXT[0, opening] for pair in visit(branch))


def scaled_control(grid):
    """Check the per-world error bound for the doubled coefficients on all legal cells."""
    weights = tuple(2 * x for x in HAND)
    for names in range(1, 17):
        for repeats in range(names + 1):
            s = names + repeats
            floor = lower((*weights, 1), s, 16 * repeats)
            signed = floor if names == 1 else -floor - 1
            require(51 * (3 * s * SCALE - signed) < 6 * s * SCALE, "envelope violation")
    info = {}
    mask, _ = solve(grid, {"scaled": weights}, also_fine=False, margins=info)
    for choices in (mask, info["scaled"][1][None]):
        require(bounds(grid, choices).tolist() == [[[9, 10]], [[9, 10]]], "doubled control")


def main():
    instrument = circuit()
    forced = instrument.check()
    tables = instrument.tables()
    for key, v in zip(("x", "y", "z", "control"), (X, Y, Z, CONTROL), strict=True):
        require(tables[key].columns == (*ORDINARY, v), "wrong circuit predictions")
    columns = np.array([[tables["x"].columns, tables[v].columns] for v in "yz"])
    grid = Grid(columns)
    success = grid.w * (3 - 2 * grid.specimens > 0)
    prices = optimal(grid, success, grid.legal)[2]
    require(np.array_equal(prices, forced), "thresholded planner")
    require(forced == ((9, 8, 8, 8, 4, 2, 7), (8, 10, 8, 6, 8, 2, 7)), "forced openings")
    intervals = {}
    masks, _ = solve(grid, {"hand": HAND}, also_fine=False, margins=intervals)
    bins = np.rint(1_000_000 * scores(grid, encapsulate(grid), "hand", HAND)[:, 0])
    margin, possible = intervals["hand"]
    for mode, choices in (("six decimals", masks), ("real enclosures", possible[None])):
        require(choices[0, :, 0].tolist() == [0b110, 0b010], "opening", mode)
        require(bounds(grid, choices).tolist() == [[[8, 10]], [[8, 10]]], "success bounds", mode)
    scaled_control(grid)
    print("Forced counts", forced)
    print("Rounded smooth scores", (bins / 1_000_000).tolist())
    for j in range(3):
        print(f"Cells on A starting with test {j}", leaves(grid, masks[0, 0], j))
    print("Minimum certified margin in ticks", margin)
    print("The thresholded planner solves 9 + 10 worlds. The smooth planner solves 8 + 10.")
    print("Doubling the hand coefficients recovers 9 + 10 with a bound covering all 152 cells.")


if __name__ == "__main__":
    main()
