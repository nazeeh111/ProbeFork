"""Small unpruned comparisons and targeted attacks on copies of real paths."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations_with_replacement, product

from . import VIEWS, require
from .menus import Menu
from .replay import audit, message, trace
from .tree import optimize


def literal(arms, h, view):
    """Keep every world explicit, allow all unused tests, compare tuples."""

    def solve(active, free, left):
        groups = defaultdict(dict)
        for side, names in active.items():
            key = message(view, side, names, arms[side], free) if left else ()
            groups[key][side] = names
        won = neg_cost = 0
        for population in groups.values():
            best = (
                sum(
                    len(ids) for s, ids in population.items() if len({arms[s][i] for i in ids}) == 1
                ),
                0,
            )
            if left:
                for j in free:
                    branches = defaultdict(lambda: defaultdict(list))
                    for s, ids in population.items():
                        for i in ids:
                            branches[arms[s][i][j]][s].append(i)
                    later = tuple(k for k in free if k != j)
                    wins, cost = 0, -sum(map(len, population.values()))
                    for branch in branches.values():
                        a, b = solve(branch, later, left - 1)
                        wins += a
                        cost += b
                    best = max(best, (wins, cost))
            won += best[0]
            neg_cost += best[1]
        return won, neg_cost

    worlds = {s: range(len(a)) for s, a in enumerate(arms)}
    won, neg = solve(worlds, tuple(range(len(arms[0][0]))), h)
    return won, -neg


def small():
    # A complete enumeration includes duplicates, unequal partitions and
    # readings which disclose the arm while constant on either arm alone.
    # Identical opening messages. On test 0 the reader will credit the
    # first instrument only. The deadline does not release another message.
    menu = Menu("deadline", (("00", "00", "11", "11"), ("00", "01", "10", "11")))
    paths = [[[[0], 3 if i < 2 else 12, credit] for i in range(4)] for credit in (1, 0)]
    for view in VIEWS:
        arms, nodes = trace(menu, 1, view, paths)
        require(nodes == (2 if view == "known" else 1), "terminal message")
        require(arms == [[4, 4, 0], [0, 4, 0]], "setting-specific interpretation")
    choices = tuple(combinations_with_replacement(("00", "01", "10", "11"), 2))
    cases = 0
    for arms in product(choices, repeat=2):
        for h, (values, _) in optimize(arms, (1, 2)).items():
            for view in VIEWS:
                require(values[view] == literal(arms, h, view), "literal search", arms, h, view)
                cases += 1
    return cases


def aperture(menu):
    """A forecast matters despite an identical all-splitting mask."""
    free = (0, 2, 3, 5, 6)
    expected = ((1, 1, 0, 2, 1), (1, 1, 0, 0, 1))
    for side, words in enumerate(menu.arms):
        live = [i for i, w in enumerate(words) if w[4] == w[1] == "1"]
        require(len(live) == 5 and all(message("mask", side, live, words, free)), "aperture mask")
        require(
            message("counts", side, live, words, free)[3] == (2 + side, 3 - side),
            "aperture forecast",
        )
        wins = []
        for j in free:
            blocks = [[i for i in live if words[i][j] == bit] for bit in "01"]
            if (side, j) == (0, 5):
                require(blocks[0] == [9, 11] and words[9] == words[11], "left ambiguity")
            if (side, j) == (1, 0):
                require(blocks[0] == [5], "right singleton")
            wins.append(sum(len(g) for g in blocks if len({words[i] for i in g}) == 1))
        require(tuple(wins) == expected[side], "aperture payoffs")


def faults(menu, pair):
    """Require the indicated failure for each mutation of a verified record."""
    aperture(menu)
    answers = optimize(menu.arms, (3, 4))
    size = menu.validate()
    rejected = []

    def check(attack, edited, reason):
        budget = edited["budget"]
        try:
            audit(menu, budget, edited, answers[budget], size)
        except ValueError as err:
            require(err.args[0] == reason, "unexpected fault", attack, err)
            rejected.append(attack)
            return
        raise ValueError("accepted corruption", attack)

    three, four = pair
    for entry in pair:
        h = entry["budget"]
        audit(menu, h, entry, answers[h], size)

    wrong = deepcopy(three)
    wrong["weight"] += 1
    check("wrong weight", wrong, "metadata")

    wrong = deepcopy(three)
    moves = wrong["scores"]["raw"]["paths"][0][0][0]
    moves[:2] = moves[1::-1]  # Same tests, cost, mask, credit and pooled totals.
    check("private ordering", wrong, "nonpublic decision")

    wrong = deepcopy(three)
    wrong["scores"]["mask"] = wrong["scores"]["counts"]
    check("secret counts", wrong, "nonpublic decision")

    wrong = deepcopy(three)
    wrong["scores"]["raw"]["paths"][0][0][1] ^= 2
    check("wrong survivor set", wrong, "terminal set")

    wrong = deepcopy(three)
    wrong["scores"]["raw"]["paths"][0][0][2] ^= 1
    check("forged success", wrong, "terminal credit")

    wrong = deepcopy(three)
    wrong["scores"]["raw"]["paths"][0][0][0] = [0, 0]
    check("repeat purchase", wrong, "duplicate test")

    wrong = deepcopy(three)
    wrong["scores"]["raw"]["paths"][0][0][0] = [0, 1, 2, 3]
    check("late purchase", wrong, "deadline")

    wrong = deepcopy(three)
    all_live = (1 << menu.n) - 1
    paths = [[[[], all_live, 0] for _ in range(menu.n)] for _ in range(2)]
    wrong["scores"]["raw"] = {"paths": paths, "won": 0, "tests": 0, "unique": 0}
    check("legal but suboptimal early stop", wrong, "suboptimal")

    wrong = deepcopy(four)
    extra = wrong["scores"]["raw"]
    require(extra["won"] == 2 * menu.n, "cost control needs complete certification")
    for settings in extra["paths"]:
        for moves, _, _ in settings:
            if len(moves) < 4:
                moves.append(next(j for j in range(menu.m) if j not in moves))
                extra["tests"] += 1
    # The same public rule buys one more test at each early stop.
    # Each response class is already complete so every claim stays true.
    check("same success at higher cost", wrong, "suboptimal")
    return rejected
