"""Exhaustive checks of the three proof requirements."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction

from .literal import MODES, SETTINGS, ALL, Panels, members, require
from .messages import codes, evaluate
from .theory import rates, frontier, mode


def prices(matrix, mixture, n):
    normalized = tuple((Fraction(s, n), Fraction(c, n)) for s, c in matrix)
    return normalized, tuple(Fraction(c, n) for c in mixture)


def replay(panels, mask, target):
    """Price an explicit policy by partitioning trials on complete observed paths."""
    plan = mode(panels.h, mask, target)
    cells = defaultdict(list)
    spent = 0
    for world in panels.worlds:
        if world[0] not in members(mask):
            continue
        history = ()
        while history in plan:
            test = plan[history]
            require(test not in dict(history) and 0 <= test < panels.width, "bad policy", history)
            history += ((test, (world[2] >> test) & 1),)
        require(len(history) <= panels.h, "over budget")
        spent += len(history)
        cells[history].append(world)
    total = 0
    classes = [0, 0, 0]
    for worlds in cells.values():
        if target == 0:
            by_setting = Counter(s for s, _, _ in worlds)
            total += sum(n == 1 for n in by_setting.values())
        elif target == 1:
            if len({j for _, j, _ in worlds}) == 1:
                total += len(worlds)
        elif len({w for _, _, w in worlds}) == 1:
            require(0 < len(worlds) <= 3, "wrong indistinguishable class", worlds)
            classes[len(worlds) - 1] += len(worlds)
            total += len(worlds)
    return (total, spent), tuple(classes)


def compare(h):
    panels = Panels(h)
    groups, nstates = panels.solve()
    rows = {}
    episodes = 0
    for g in range(1, 64):
        matrix, classes = groups[g]
        mass = g.bit_count() * panels.mass
        require(prices(matrix, classes, mass) == rates(h, g), "group formula", h, g)
        for target in range(3):
            played, split = replay(panels, g, target)
            require(
                played == matrix[target], "explicit policy", h, g, target, played, matrix[target]
            )
            if target == 2:
                require(classes == split, "explicit class counts", h, g)
            episodes += mass
        rows[str(g)] = [*matrix, classes]
    comparisons = []
    for bits, local, choices in codes():
        solutions, mixture = evaluate(groups, choices)
        matrix = [(solutions[j]["solved"], solutions[j]["spent"]) for j in MODES]
        require(
            prices(matrix, mixture, 6 * panels.mass) == frontier(h, local, bits),
            "code formula",
            h,
            bits,
            local,
            solutions,
            mixture,
        )
        comparisons.append(
            dict(
                bits=bits, local=local, candidates=len(choices), optimal=solutions, classes=mixture
            )
        )
    return dict(budget=h, states=nstates, replayed=episodes, groups=rows, codes=comparisons)


def controls():
    panels = Panels(3)
    # c is test 1 and I_0 is test 2. The star comprises all settings with
    # label 0 on even contexts. Find each leaf by filtering the joint table.
    star = sum(1 << i for i, x in enumerate(SETTINGS) if x & 1)

    def leaf(mask, history, required):
        live = panels.start[mask]
        for j, b in history:
            live &= panels.ones[j] if b else ~panels.ones[j]
        earned = panels.stop(live)
        require(live.bit_count() == max(required) and earned == required, "terminal controls")
        return earned

    return {
        "same_name_uncertain_word": leaf(ALL, [(0, 0), (2, 1)], (6, 6, 0)),
        "three_settings_one_complete_word": leaf(ALL, [(0, 0), (1, 0), (2, 1)], (3, 3, 3)),
        "each_reader_knows_different_name": leaf(star, [(0, 0), (1, 0), (2, 0)], (3, 0, 0)),
    }
