"""Check an archived policy as a tree of reachable public records."""

from collections import defaultdict

from . import VIEWS, require


def message(view, side, live, words, free):
    if view == "known":
        return side
    if view == "raw":
        return ()
    # No information from the grader enters the decision.
    yes = [sum(words[i][j] == "1" for i in live) for j in free]
    if view == "mask":
        return tuple(0 < y < len(live) for y in yes)
    require(view == "counts", "unknown interface")
    return tuple((len(live) - y, y) for y in yes)


def trace(menu, budget, view, paths):
    """Group worlds by *all* disclosures and answers before each choice.

    Each call covers one history before the next message. All worlds in
    each message group must buy the same test or stop together.
    """
    n = menu.n
    require(len(paths) == 2 and all(len(side) == n for side in paths), "missing trials")
    for side in paths:
        for steps, live, credit in side:
            require(type(steps) is list and len(steps) <= budget, "deadline")
            require(all(type(j) is int and 0 <= j < menu.m for j in steps), "illegal index")
            require(len(set(steps)) == len(steps), "duplicate test")
            require(type(live) is int and type(credit) is int, "terminal types")
    arms = [[0, 0, 0] for _ in paths]
    nodes = 0

    def replay(possible, free, depth):
        nonlocal nodes
        groups = defaultdict(dict)
        for s, live in possible.items():
            # A deadline forces interpretation with no further message.
            public = () if depth == budget else message(view, s, live, menu.arms[s], free)
            groups[public][s] = live
        for group in groups.values():
            nodes += int(depth < budget)
            moves = set()
            for s, live in group.items():
                for i in live:
                    tape = paths[s][i][0]
                    moves.add(tape[depth] if len(tape) > depth else None)
            require(len(moves) == 1, "nonpublic decision", menu.name, view, depth)
            (test,) = moves
            if test is None:
                # Interpretation knows the actual arm. Within that arm
                # messages are functions of the purchased readings, so
                # this is exactly the set of compatible names.
                for s, live in group.items():
                    mask = sum(1 << i for i in live)
                    win = int(len({menu.arms[s][i] for i in live}) == 1)
                    for i in live:
                        _, claimed, credit = paths[s][i]
                        require(mask == claimed, "terminal set", menu.name, view, s, i)
                        require(credit == win, "terminal credit", menu.name, view, s, i)
                    arms[s][0] += len(live) * win
                    arms[s][1] += depth * len(live)
                    arms[s][2] += int(len(live) == 1)
            else:
                require(test in free and depth < budget, "invalid action")
                later = tuple(j for j in free if j != test)
                branches = defaultdict(lambda: defaultdict(list))
                for s, live in group.items():
                    for i in live:
                        branches[menu.arms[s][i][test]][s].append(i)
                for child in branches.values():
                    replay(child, later, depth + 1)

    replay({0: range(n), 1: range(n)}, tuple(range(menu.m)), 0)
    return arms, nodes


def audit(menu, budget, row, optimum, largest):
    totals, single = optimum
    expected = {
        "menu": menu.name,
        "n": menu.n,
        "m": menu.m,
        "budget": budget,
        "weight": menu.weight,
        "largest_class": largest,
    }
    require(set(row) == {"scores", *expected}, "record fields")
    for key, value in expected.items():
        require(type(row[key]) is type(value) and row[key] == value, "metadata", key, menu.name)
    scores = row["scores"]
    require(set(scores) == set(VIEWS), "missing policy")
    checked = {}
    for view in VIEWS:
        score = scores[view]
        require(set(score) == {"won", "tests", "unique", "paths"}, "score schema")
        arms, nodes = trace(menu, budget, view, score["paths"])
        combined = tuple(map(sum, zip(*arms)))
        for k, value in zip(("won", "tests", "unique"), combined, strict=True):
            require(type(score[k]) is int and score[k] == value, "reported total", view, k)
        require(combined[:2] == totals[view], "suboptimal", menu.name, budget, view)
        if view == "known":
            require(tuple(tuple(a[:2]) for a in arms) == single, "informed optimum")
        checked[view] = (arms, nodes)
    if budget == 3:
        r, m, c, _ = (totals[v][0] for v in VIEWS)
        require(largest * (m - r) + (largest + 3) * (c - m) <= largest * menu.n, "mask bound")
        z = (c - m + largest - 1) // largest
        require(c - r + 3 * z <= menu.n, "integer class bound")
        require(c - r + largest * z <= 8 * largest, "integer depth bound")
    return checked
