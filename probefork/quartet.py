"""Four isometric diagnosis tasks with a fixed, shared library.

One phase or input vector selects one of four last readings. All six
pairings match on every fixed profile. The two three-level trees are
deliberately restricted root policies, not the learned neural selectors.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product

from .core import Panel, Table
from .generate import Family
from .realize import circuit

OLD = (43692, 13104, 50112, 64512)
PHASES = (8314, 4282, 1594, 2362)
CONTROL = 63
# A single gradient has the same distribution under every assignment.
TREES = ((0, 1, 2, 2, 1, 2, 3), (2, 1, 0, 4, 0, 4, 1))
# A separate example attains the best count conditional on either opening.
OPTIMAL_TREES = ((0, 2, 1, 4, 4, 1, 3), (1, 2, 0, 4, 2, 4, 0))


def _role(value):
    if type(value) is not int or value not in range(4):
        raise ValueError("a quartet setting must be an integer from 0 through 3")
    return value


def columns(order: int = 2) -> Table:
    """Common tests, all four alternative final tests, then one control."""
    if type(order) is not int or not 2 <= order <= 12:
        raise ValueError("explicit expansion requires order 2 through 12")
    d = order - 2
    size = 1 << d
    tile = sum(1 << (16 * i) for i in range(size))
    shares = tuple(sum(65535 << (16 * i) for i in range(size) if (i >> j) & 1) for j in range(d))
    parity = sum(65535 << (16 * i) for i in range(size) if i.bit_count() % 2)
    ordinary = tuple(c * tile for c in OLD) + shares
    options = tuple((c * tile) ^ parity for c in (*PHASES, CONTROL))
    return Table(16 * size, ordinary + options)


def tables(order: int = 2) -> tuple[Table, ...]:
    """Settings indexed by a polarity flip (low bit) and test swap (high bit)."""
    t = columns(order)
    return tuple(Table(t.n, (*t.columns[:-5], x)) for x in t.columns[-5:-1])


def _stripes(bits):
    """Six unit stripes encode the four bits at the phase-controlled pixel."""
    count = sum(bits)
    if count == 0:
        return (0, 0, 0, 2, 2, 2)
    if count == 4:
        return (0,) * 6
    if count == 1:
        # Field 2 times the reference direction.
        angle = bits.index(1)
        return (angle, angle, 0, 0, 2, 2)
    if count == 2:
        # Field with two adjacent components of magnitude two. Its
        # powers are 20 and 4 when the squared period is factored out.
        for i in range(4):
            j = (i+1) % 4
            if bits[i] and bits[j]:
                return (i, i, j, j, 0, 2)
    if count == 3:
        # Field 4 times the direction opposite the dark setting.
        angle = (bits.index(0) + 2) % 4
        return (angle, angle, angle, angle, 0, 2)
    raise ValueError("pattern unavailable at the four-phase pixel")


def _grating(t):
    # One frequency per ordinary measurement, then control and phase pixels.
    # All settings of the last detector have the same cut and reference power.
    phases = ((1, 0), (0, -1), (-1, 0), (0, 1))
    last = t.m - 4
    pitch = 1 << max(2, last.bit_length())
    sensors = [dict(u=1, v=j, ref=[0, 0], cut=10 * pitch**2) for j in range(last)]
    control = sensors.pop()
    sensors.extend(
        dict(u=1, v=last, ref=[2 * pitch * x, 2 * pitch * y], cut=10 * pitch**2) for x, y in phases
    )
    sensors.append(control)
    hypotheses = []
    for row in t.rows():
        frequencies = [_stripes((bit,) * 4) for bit in (*row[:-5], row[-1])]
        frequencies.append(_stripes(row[-5:-1]))
        holes = []
        for j, offsets in enumerate(frequencies):
            for i, phase in enumerate(offsets):
                start = (6 * j + i) * pitch
                for y in range(pitch):
                    holes.append([start + (phase * (pitch // 4) - j * y) % pitch, y, 1])
        hypotheses.append(dict(sites=holes))
    spec = dict(period=pitch, geometry="grating", stripes=6 * (last + 1))
    return dict(domain="optics", apparatus=spec, hypotheses=hypotheses), sensors


def instrument(device: str = "grating", order: int = 2) -> Panel:
    """Execute the union of available settings for construction and verification.

    In an episode use family() below. Only one of the four settings is offered.
    """
    if device not in ("grating", "circuit"):
        raise ValueError("expected grating or circuit")
    if type(order) is not int or not 2 <= order <= 6:
        raise ValueError("explicit instruments support orders 2 through 6")
    t = columns(order)
    obj, sensors = (_grating if device == "grating" else circuit)(t)
    panel = Panel.from_dict(dict(**obj, probes=sensors, invert=[0] * t.m))
    if panel.compile() != t:
        raise ValueError("apparatus failed to realize the declared columns")
    return panel


def family(i: int, j: int, *, order: int = 2, device: str = "grating") -> Family:
    """Two of the settings on the same apparatus, with a conservative control."""
    if _role(i) == _role(j):
        raise ValueError("choose two distinct settings")
    obj = instrument(device, order).as_dict()
    options = obj["probes"][-5:]
    obj["probes"] = obj["probes"][:-5]
    obj["invert"] = obj["invert"][:-5]
    arms = dict(left=[options[i], 0], right=[options[j], 0], control=[options[-1], 0])
    result = Family.from_dict(dict(base=obj, slot=len(obj["probes"]), arms=arms))
    result.check()
    return result


def action(
    role: int,
    tree: int,
    history: tuple[tuple[int, int], ...],
    order: int = 2,
    *,
    optimal: bool = False,
) -> int:
    """A policy with a binary stochastic root, transported to a named setting.

    At higher order, first buy the extra ordinary parity coordinates. The policy
    then uses the chosen seed tree with the last bit's polarity corrected.
    It has no access to the other three settings' observations or to the row.
    """
    _role(role)
    if type(order) is not int or not 2 <= order <= 12:
        raise ValueError("expected order 2 through 12")
    if type(tree) is not int or tree not in (0, 1) or len(history) >= order + 1:
        raise ValueError("unknown tree or history too long")
    offset = node = 0
    for t in range(len(history) + 1):
        if t < order - 2:
            query = 4 + t
        else:
            index = (OPTIMAL_TREES if optimal else TREES)[tree][node]
            query = (
                order + 2 if index == 4 else (5 - index if index in (2, 3) and role & 2 else index)
            )
        if t == len(history):
            return query
        j, value = history[t]
        if j != query or type(value) is not int or value not in (0, 1):
            raise ValueError("measurement inconsistent with tree")
        if t < order - 2:
            offset ^= value
        else:
            polarity = offset if j == order + 2 else int(j == 0 and role & 1)
            node += 1 + ((1 << (order - t)) - 1) * (value ^ polarity)
    raise AssertionError("no next query")


def payoff(t: Table, role: int, tree: int, *, optimal: bool = False) -> int:
    """Bit mask of truths that tree diagnoses in an isolated menu."""
    order = t.m - 3
    if not 2 <= order <= 12 or t.n != 16 << (order - 2):
        raise ValueError("expected a quartet table")
    mask = 0
    for i in range(t.n):
        path = ()
        for _ in range(order + 1):
            j = action(role, tree, path, order, optimal=optimal)
            path += ((j, t.read(i, j)),)
            if (live := t.survivors(path)).bit_count() == 1:
                mask |= live
                break
    return mask


def distribution(
    partners: tuple[int, ...], alpha=Fraction(1, 2), *, optimal: bool = False
) -> Counter:
    """Exact histogram of the average ascent gradient on 256 equiprobable draws.

    Index each estimator by one of the four menus. All use the same truth,
    independent fair binary tree selections and the policy mean baseline.
    Pass optimal=True for the variant with count-optimal continuations.
    The coefficient is rational and applied symmetrically to all episodes.
    """
    if (
        len(partners) != 4
        or set(partners) != set(range(4))
        or any(_role(j) == i for i, j in enumerate(partners))
    ):
        raise ValueError("partner indices must form a derangement")
    if type(alpha) not in (int, Fraction):
        raise ValueError("expected a rational coefficient")
    baseline = 7 if optimal else 5
    success = [[payoff(t, i, c, optimal=optimal) for c in (0, 1)] for i, t in enumerate(tables())]
    counts = Counter()
    for row in range(16):
        for draws in product((0, 1), repeat=4):
            # Centered reward times 32. The score is (2*c - 1)/2.
            y = [32 * ((success[i][c] >> row) & 1) - baseline for i, c in enumerate(draws)]
            g = sum((2 * c - 1) * (y[i] - alpha * y[partners[i]]) for i, c in enumerate(draws))
            counts[Fraction(g, 256)] += 1
    return counts
