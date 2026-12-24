"""Project the six local bits. No optimal-policy computation is assumed."""

from collections import Counter
from itertools import combinations, permutations, product
from math import factorial

from . import require

D = {
    "L": ("001 111 010 100 011", "101"),
    "G": ("001 111", "010 100"),
    "W": ("001 111 010", "100 101 011"),
}
BITS = "abhtve"


def _rows(kind: str, phase: int, with_e_pair: bool):
    for f in range(2):
        v = f ^ phase
        for w in range(2):
            yield "P", f, (w, w, 0, 0, v, w ^ f)
        for word in D[kind][f].split():
            a, b, h = map(int, word)
            for i in range(2):
                yield "D", f, (a, b, h, f if kind == "G" else 0, v, i)
        if with_e_pair and kind == "G":
            for w, i in product(range(2), repeat=2):
                yield "E", f, (w, 1 - w, 1 - f, f, v, i)


def _projections(kind: str, phases: tuple[int, ...], drop_e_pair=False):
    # One missing exterior bit permits one more local purchase but admits both phases.
    limit = len(phases) + 2
    for n in range(limit + 1):
        # A spare purchase may separate every E row from every raw row.
        rows = [r for phase in phases for r in _rows(kind, phase, n == limit and not drop_e_pair)]
        for cols in combinations(range(6), n):
            keys = [tuple(word[j] for j in cols) for _, _, word in rows]
            sizes = Counter(keys)
            hits = [r for r, key in zip(rows, keys, strict=True) if r[0] != "E" and sizes[key] == 1]
            yield "".join(BITS[j] for j in cols), hits


def _admissible(kind, tests, name, f, row):
    """Use the necessary conditions in the proof independently of projection."""
    a, b, _, _, _, i = row
    # Both-copy paths in the table have the same condition in either order.
    copy = 0 if "a" in tests else 1
    w = row[copy]
    if kind == "L":
        if f != 1:
            return False
        if "e" in tests:
            return tests in ("ave", "bve") and copy != i
        if tests in ("abv", "ahv", "bhv"):
            return name == "P"
        return name == "P" and tests in ("av", "bv", "atv", "btv") and w == copy
    if kind == "G":
        expected = ("ahv", "bhv") if f == 0 else ("atv", "btv", "abv")
        return name == "P" and tests in expected
    if name == "D":
        # At most one label works for this projected primary value and phase.
        return tests in ("ave", "bve") and i == copy == (1 ^ f ^ w)
    return (
        (tests == "abv" and f == 1)
        or (tests == "ahv" and f == 1 - a)
        or (tests == "bhv" and f == b)
    )


def _collisions(kind, phase):
    # Each ordered successful path maps to a projected input. For L an
    # omitted e gets the label making the first selected copy the other one.
    by_key = {}
    for tests, hits in _projections(kind, (phase,)):
        if not ("a" in tests or "b" in tests):
            continue
        for order in permutations(tests):
            copy = next(BITS.index(c) for c in order if c in "ab")
            for name, _, row in hits:
                key = row[copy], row[4]
                if kind == "L":
                    key += (row[5] if "e" in tests else 1 - copy,)
                by_key.setdefault(key, []).append((name, order, row))

    checked = 0
    for paths in by_key.values():
        for left, right in combinations(paths, 2):
            if left[2] == right[2]:
                continue
            d, p = sorted((left, right))
            require((d[0], p[0]) == ("D", "P"), "unexpected collision")
            require("e" in d[1] and "e" not in p[1], "label collision")
            # Before D buys e, all local replies match P. Other coordinates
            # outside the primary position and its group are shared as well.
            for c in d[1][: d[1].index("e")]:
                j = BITS.index(c)
                require(d[2][j] == p[2][j], "collision can diverge before e")
            checked += 1
    require(checked > 0, "missing collision cases")
    return checked


def inspect_local() -> dict:
    result = {}
    for kind in D:
        cases = {}
        for phase in (0, 1):
            winners = {}
            skipped = 0
            for tests, hits in _projections(kind, (phase,)):
                if "a" not in tests and "b" not in tests:
                    skipped += len(hits)
                    continue
                if hits:
                    winners[tests] = len(hits)
                for name, f, row in hits:
                    require(_admissible(kind, tests, name, f, row), f"{kind} rule at {tests}")
            cases[phase] = winners, skipped
        require(cases[0] == cases[1], "phase relabeling changed the projection counts")
        winners, skipped = cases[0]
        two_phases = list(_projections(kind, (0, 1)))
        require(not any(hits for _, hits in two_phases), f"{kind} missing-bit winner")
        result[kind] = {
            "eligible_per_phase": winners,
            "ordered_eligible_per_phase": sum(factorial(len(t)) * n for t, n in winners.items()),
            "without_primary_per_phase": skipped,
            "two_phase_subsets_without_winners": len(two_phases),
        }

        if kind in ("L", "W"):
            result[kind]["ordered_collision_checks"] = sum(_collisions(kind, x) for x in (0, 1))

    # On A the reversal of e makes the own-copy policy succeed exactly at f=1 in L.
    counts = Counter((1 ^ w[5], w[1 ^ w[5]], f) for _, f, w in _rows("L", 0, True))
    for i, x in product(range(2), repeat=2):
        require(counts[i, x, 1] == 1 and counts[i, x, 0] > 1, "L strategy")

    # An erroneously free E-removal would permit successes forbidden by the G rule.
    spurious = [
        (tests, name, "".join(map(str, row)))
        for tests, hits in _projections("G", (0,), drop_e_pair=True)
        for name, f, row in hits
        if "e" in tests
        and ("a" in tests or "b" in tests)
        and not _admissible("G", tests, name, f, row)
    ]
    require(bool(spurious), "deleting E should alter a G projection")
    result["negative_control_free_E_removal"] = {
        "spurious_winners": len(spurious),
        "first": list(spurious[0]),
    }
    return result
