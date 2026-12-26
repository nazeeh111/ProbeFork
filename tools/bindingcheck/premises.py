"""Finite hypotheses for the uniform opening proof, on both arms with and without a marker."""

from collections import Counter

from . import EXPECTED, require, seed
from .oracle import direct, seed_subtrees


def terminal(rows, path):
    return sum(all((word >> j & 1) == label for j, label in path) for word in rows)


def premises(name):
    pair = seed(name)
    pinned = name == "pinned8"
    m = pair.width
    e = m - 1
    require(m == 7 + int(pinned), "seed dimensions")
    marker = {32, 35, 43, 48, 56, 57, 59}
    base = seed("opening7")
    require(sorted(word if (word & 3) in (0, 3) else word ^ 3 for word in base.left)
            == sorted(base.right), "exchange symmetry before marking")
    # Cancellation and projection identities used when extra names are added.
    changed = [(a, b) for a, b in zip(base.left, base.right, strict=True) if a != b]
    sites = Counter(a & 63 for a, _ in changed)
    singles = {a & 63 for a, _ in changed if sites[a & 63] == 1}
    require(singles == {1, 2, 5, 6}, "changed singletons")
    require(all((a ^ b) == 64 and (sites[a & 63] == 2 or
                a >> 6 == ((a >> 1) ^ (a >> 2)) & 1) for a, b in changed),
            "invalid changed site")
    require(Counter(a & 68 for a in base.left if a & 3 == 0) ==
            Counter(a & 68 for a in base.left if a & 3 == 3), "diagonal projections")
    answer = {}
    for i, rows in enumerate((pair.left, pair.right)):
        u, v = i, 1-i
        low = (base.left, base.right)[i]
        if pinned:
            expected = tuple((w & 63) + int((w & 63) in marker)*64 + (w >> 6)*128 for w in low)
            require(rows == expected, "wrong extra column")
            require(all(not ((a | b) & 64) or a == b
                        for a, b in zip(pair.left, pair.right, strict=True)), "changed marked row")
        require(low[31] == 121 and low[33] == 122, "incorrect templates")
        require(direct(m, rows, 2)[0][0] == 0, "two-test success")
        roots, branches = seed_subtrees(m, rows)
        require(roots == EXPECTED[name][i], "forced values")
        require(branches[u] == [2, 2] and branches[v] == [1, 2], "opening branch values")
        require(branches[2] == [0, 2] and branches[4] == [2, 1] and branches[e] == [2, 1],
                "non-template branch values")
        require(branches[3][0] == branches[5][0] == 0, "unused branch")
        if pinned:
            require(branches[6] == [2, 1], "marker branch values")
        minority = [min(terminal(rows, [(j, b)]) for b in (0, 1)) for j in range(m)]
        require(min(minority) >= 5, "small first child")
        # Every checked child after the listed two choices contains
        # either zero or at least three seed names. Both outcomes must
        # be nonempty for the two choices splitting the templates.
        active = {0: [0, 1], 1: [0, 1], 2: [0], 4: [1], e: [1]}
        if pinned:
            active[6] = [1]
        counts = [
            (j, terminal(rows, [(j, b), (t, c)]))
            for j, values in active.items() for b in values
            for t in range(m) if t != j for c in (0, 1)
        ]
        require(all(n >= 3 or (pinned and j == 6 and n == 0) for j, n in counts),
                "small second child")
        focus = tuple(row for row in rows if not row >> u & 1)
        forced = [wins for wins, _ in direct(m, focus, 2)[1]]
        require(forced[e] == 2 and max(forced[:-1]) == 1, "unique second order")
        successful = (
            [(u, 0), (e, 0), (3, 1)], [(u, 0), (e, 1), (2, 1)],
            [(u, 1), (4, 0), (2, 1)], [(u, 1), (4, 1), (v, 1)],
            [(v, 0), (u, 0), (3, 1)], [(v, 1), (4, 0), (2, 1)],
        )
        templates = [s + 64*int(pinned) + pair.e for s in (57, 58)]
        if pinned:
            for j in range(m):
                if j != 6:
                    for label in (0, 1):
                        path = [(6, 1), (j, label)]
                        require(terminal(rows, path) or not terminal(templates, path),
                                "additional names enter an empty child")
        for path in successful:
            require(terminal(rows, path) == 1 and terminal(templates, path) == 0,
                    "claimed uncontaminated success", path)
        answer["AB"[i]] = dict(minority=minority, two_choice_cells=len(counts),
                               empty=sum(n == 0 for _, n in counts),
                               smallest=min(n for _, n in counts if n), zero_branch=forced)
    return answer
