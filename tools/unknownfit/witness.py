"""A circuit pair with identical unmasked opening features and disjoint best openings.

The construction extends the train-00890 circuit with passive readout logic.
Both variants have the same added gates. Only one offered probe differs.
This uses the training archive and the Python standard library.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from copy import deepcopy
from functools import cache
from itertools import combinations, product
from pathlib import Path

from . import DATA, PLAN, STUDY, TRAIN, digest, require

SOURCE = "train-00890"
TAPS = (("xor", 41, 43), ("or", 38, 44), ("xor", 35, 45), ("and", 16, 46))
TESTS = range(7)
WORLDS = tuple(range(32))
EXCHANGES = ((3, 5), (4, 8))


def source():
    require(digest(STUDY / "PROTOCOL.md") == PLAN and digest(DATA) == TRAIN, "witness inputs")
    with gzip.open(DATA, "rb") as rows:
        for line in rows:
            item = json.loads(line)
            if item["id"] == SOURCE:
                return item
    raise ValueError("missing witness source")


def systems():
    """Two complete family specifications in the repository's circuit format."""
    left = deepcopy(source()["family"])
    require(left["slot"] == 0 and left["base"]["apparatus"]["out"] == 43, "source layout")
    left["base"]["apparatus"]["gates"].extend([list(g) for g in TAPS])
    other = deepcopy(left)
    other["arms"]["right"] = [{"wire": 47, "vector": 35}, 1]
    return left, other


def run(gates, specimen, vector):
    """One wire at a time, one physical setting, one fault and one input assignment."""
    wire = [(vector >> p) & 1 for p in range(8)]
    for j, (op, a, b) in enumerate(gates, start=8):
        require(0 <= a < j and 0 <= b < j, "readout topology")
        x, y = wire[a], wire[b]
        value = {"and": x*y, "or": max(x, y), "xor": (x+y) % 2}[op]
        wire.append(specimen["stuck"] if specimen["site"] == j else value)
    return wire


def compile_pair(family):
    base = family["base"]
    gates = base["apparatus"]["gates"]
    require(len(gates) == 40 and all(f["site"] < 44 for f in base["hypotheses"]),
            "fault scope")
    table = []
    for setting in ("left", "right"):
        tests = list(zip(base["probes"], base["invert"], strict=True))
        tests.insert(family["slot"], family["arms"][setting])
        for fault in base["hypotheses"]:
            signals = [run(gates, fault, probe["vector"])[probe["wire"]] ^ invert
                       for probe, invert in tests]
            table.append(tuple(signals))
    return tuple(table)


def columns(table):
    return [[sum(table[16*s+i][j] << i for i in range(16)) for j in TESTS] for s in range(2)]


def live(table, history):
    return tuple(i for i, row in enumerate(table) if all(row[j] == y for j, y in history))


def scores(table, kept):
    """Count successful worlds, charging each setting only for its own specimen."""
    counts = Counter(i//16 for i in kept)
    return (len(kept)*int(len({i % 16 for i in kept}) == 1),
            int(counts[0] == 1) + int(counts[1] == 1),
            len(kept)*int(len({table[i] for i in kept}) == 1))


def record(table, kept):
    """Sufficient integer inputs for recovering all 13 coordinates without rounding."""
    a = sum(i < 16 for i in kept)
    b = len(kept)-a
    ones = [sum(table[i][j] for i in kept) for j in TESTS]
    return [len(kept), len({i % 16 for i in kept}), len({table[i] for i in kept}),
            min(a, b), max(a, b), [min(v, len(kept)-v) for v in ones]]


def audit(a, b):
    original = source()["columns"]
    pair = columns(a)
    require(pair == [original["left"], original["right"]], "passive readout")
    require(pair[0] == columns(b)[0] and pair[1][1:] == columns(b)[1][1:],
            "other probe changed")
    exchange = list(WORLDS)
    for i, j in EXCHANGES:
        exchange[i+16], exchange[j+16] = exchange[j+16], exchange[i+16]
    require(all(a[exchange[i]] == b[i] for i in WORLDS), "right setting row swaps")
    for t in (a, b):
        require(all((t[i] == t[j]) == (t[i+16] == t[j+16])
                    for i, j in combinations(range(16), 2)), "partition match")
        require(all(sum(r[j]*r[k] for r in t[:16]) == sum(r[j]*r[k] for r in t[16:])
                    for j, k in product(TESTS, repeat=2)), "two-test match")

    root, changed, checks = [], [0]*4, 0
    for depth in range(4):
        for tests in combinations(TESTS, depth):
            for answers in product((0, 1), repeat=depth):
                state = tuple(zip(tests, answers, strict=True))
                left, right = live(a, state), live(b, state)
                u, v = record(a, left), record(b, right)
                require(u[:1]+u[2:] == v[:1]+v[2:], "masked observation", state)
                require(scores(a, left)[1:] == scores(b, right)[1:], "other scores")
                checks += 1
                changed[depth] += int(u != v)
                if depth == 1:
                    require(u == v, "opening mismatch", state)
                    root.append(u)
    return {"left": pair[0], "right_original": pair[1], "right_alternate": columns(b)[1],
            "opening_records": root, "masked_records_equal": checks,
            "unmasked_records_different_by_depth": changed}


def split(table, kept, j):
    return [tuple(i for i in kept if table[i][j] == y) for y in (0, 1)]


def optimum(a, b):
    """Three separate recurrences on the same observations. A, B, then one common tree."""
    @cache
    def solve(u, v, h):
        y, z = scores(a, u)[0], scores(b, v)[0]
        if not h:
            return ((y, None), (z, None), (y+z, None))
        choices = []
        for j in TESTS:
            x0, x1 = split(a, u, j)
            y0, y1 = split(b, v, j)
            require((len(x0), len(x1)) == (len(y0), len(y1)), "public branches")
            if x0 and x1:
                l = solve(x0, y0, h-1)
                r = solve(x1, y1, h-1)
                choices.append(tuple((p+q, [j, c0, c1])
                                     for (p, c0), (q, c1) in zip(l, r, strict=True)))
        if not choices:
            return ((y, None), (z, None), (y+z, None))
        return tuple(max(column, key=lambda x: x[0]) for column in zip(*choices, strict=True))

    roots = []
    for j in TESTS:
        x0, x1 = split(a, WORLDS, j)
        y0, y1 = split(b, WORLDS, j)
        require(all((x0, x1, y0, y1)), "constant initial test")
        low, high = solve(x0, y0, 2), solve(x1, y1, 2)
        roots.append([(p[0]+q[0], [j, p[1], q[1]]) for p, q in zip(low, high, strict=True)])
    rows = list(zip(*roots, strict=True))
    values = [[v[0] for v in row] for row in rows]
    trees = [max(row, key=lambda e: e[0])[1] for row in rows]
    independent = max(values[0]) + max(values[1])
    shared = max(x+y for x, y in zip(values[0], values[1], strict=True))
    common = max(values[2])
    require(common <= shared < independent, "opening collision")
    return {"forced_original": values[0], "forced_alternate": values[1],
            "forced_same_tree": values[2], "separate": independent,
            "common_opening": shared, "common_tree": common, "trees": trees}


def execute(table, tree):
    """Check each policy certificate by running all 32 underlying worlds."""
    count = 0
    for truth in WORLDS:
        history, cursor = [], tree
        while cursor is not None:
            j, c0, c1 = cursor
            kept = live(table, history)
            require(len(history) < 3 and {table[i][j] for i in kept} == {0, 1}, "legal test")
            y = table[truth][j]
            history.append((j, y))
            cursor = c1 if y else c0
        kept = live(table, history)
        require(len(history) == 3 or len({table[i] for i in kept}) == 1, "premature stop")
        count += int(all(i % 16 == truth % 16 for i in kept))
    return count


def verify():
    a, b = map(compile_pair, systems())
    facts = audit(a, b)
    bound = optimum(a, b)
    u, v, joint = bound["trees"]
    require(execute(a, u) + execute(b, v) == bound["separate"], "independent witness")
    require(execute(a, joint) + execute(b, joint) == bound["common_tree"], "single tree")
    return {"source": SOURCE, "gates": [list(x) for x in TAPS], "right_probe": [35, 47, 1],
            "row_exchanges": [list(x) for x in EXCHANGES], **facts, **bound}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    result = verify()
    if not args.emit:
        reference = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(result == reference, "changed witness")
    print(json.dumps(result, indent=2, sort_keys=True))
