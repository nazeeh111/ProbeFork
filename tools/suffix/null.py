"""Sharp size of an irrelevant intervention that can alter a policy's value.

See null.md. Use --proof for an integer/rational, standard-library check.
The default also replays every numerical policy from archived action scores.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from math import comb
from pathlib import Path

from probefork import Oracle, Table

from .model import ensure, side

EVIDENCE = Path(__file__).resolve().parent / "evidence"
CASES = {
    "b3": (3, (1, 3, 2), None),
    "b4": (4, (1, 3, 2), "grid:239"),
    "b3_extra": (3, (5, 7, 6), "grid:179"),
    "b4_extra": (4, (2, 3, 4), "smol:191"),
}


def joint(budget, labels=(1, 3, 2)):
    """Old prefix and code bits, followed by two probes and the control."""
    ensure(3 <= budget <= 12, "bounded explicit construction only")
    d = budget - 1
    second, common, double = labels
    width = d + max(labels).bit_length()
    rows = []
    for p in range(1 << d):
        parity = p.bit_count() % 2
        for code, bit in ((0, parity), (second, 1 - parity)):
            rows.append(p | (code << d) | ((2 - bit) << width))
    rows.extend(
        [common << d, (common << d) | 1, (double << d) | 2, (double << d) | 2 | (3 << width)]
    )
    cols = tuple(sum(((v >> j) & 1) << i for i, v in enumerate(rows)) for j in range(width + 2))
    return Table(len(rows), (*cols, (1 << cols[-1].bit_count()) - 1))


def arms(j):
    return tuple(Table(j.n, (*j.columns[:-3], c)) for c in j.columns[-3:-1])


def words(t):
    return tuple(sum(x << i for i, x in enumerate(row)) for row in t.rows())


def compare(a, b, budget):
    old = Table(a.n, a.columns[:-1])
    ensure(a.columns[:-1] == b.columns[:-1] and len(old.blocks) == a.n - 1, "old classes")
    va, vb = words(a), words(b)
    ensure(len(set(va)) == len(set(vb)) == a.n, "incomplete refinement")
    first = a.m + 1
    for subset in range(1 << a.m):
        x, y = (Counter(v & subset for v in w) for w in (va, vb))
        ensure(sorted(x.values()) == sorted(y.values()), "batch profile mismatch")
        if x != y:
            first = min(first, subset.bit_count())
    ensure(first == budget + 1, "incorrect matching order")
    return first


def policy(t, budget):
    """Propagate extrema over every tie of the pointwise rule in null.md."""
    full = words(t)

    def score(n, h, sides):
        small = min(map(len, sides))
        if h >= 4:
            return -abs(Fraction(small, n) - Fraction(1 << (h - 1), (1 << h) + 4))
        if h == 1:
            return -Fraction(small, n)
        first = min(side(tuple(sorted(part))) for part in sides)
        return Fraction(small, n) - Fraction(first[10], max(1, comb(small, 2)))

    @cache
    def visit(live, h):
        if len(live) == 1:
            return 1, 1
        if not h:
            return 0, 0
        scores = []
        for j in range(t.m):
            parts = tuple(tuple(x for x in live if ((x >> j) & 1) == b) for b in (0, 1))
            if all(parts):
                scores.append((score(len(live), h, parts), parts))
        top = max(v for v, _ in scores)
        options = []
        for v, (left, right) in scores:
            if v == top or (h == 3 and len(live) == 12):
                lo, hi = visit(left, h - 1), visit(right, h - 1)
                totals = lo[0] + hi[0], lo[1] + hi[1]
                if h == 3 and len(live) == 12:
                    checked.append((str(v), *totals))
                if v == top:
                    options.append(totals)
        return min(x for x, _ in options), max(y for _, y in options)

    checked = []
    low, high = visit(full, budget)
    visit.cache_clear()
    ensure(low == high, "controlled policy depends on a tie")
    return {"count": low, "seed_actions": checked}


def proof():
    out = {}
    for budget in range(3, 8):
        a, b = arms(joint(budget))
        ensure((a.n, a.m) == ((1 << budget) + 4, budget + 2), "wrong boundary")
        order = compare(a, b, budget)
        x, y = policy(a, budget), policy(b, budget)
        ensure((x["count"], y["count"]) == (a.n - 6, a.n - 8), "pointwise reversal lost")
        out[str(budget)] = {"n": a.n, "m": a.m, "first_difference": order, "left": x, "right": y}
    return out


def evaluate(t, states, budget, y, code, idx):
    """Direct counts and bounds allowing 0.001 perturbations per score."""
    value = {}
    for s, h in sorted(states, key=lambda z: z[1]):
        if s.bit_count() == 1:
            value[s, h] = (1, 1, 1)
            continue
        scores = {j: float(y[code[pair[idx]]]) for j, pair in states[s, h].items()}
        best = max(scores, key=scores.get)
        candidates = {}
        for j, v in scores.items():
            if scores[best] - v > 0.002:
                continue
            a = s & t.columns[j]
            children = [
                value[u, h - 1] if h > 1 else (int(u.bit_count() == 1),) * 3 for u in (a, s ^ a)
            ]
            candidates[j] = tuple(x + y for x, y in zip(*children, strict=True))
        value[s, h] = (
            candidates[best][0],
            min(x[1] for x in candidates.values()),
            max(x[2] for x in candidates.values()),
        )
    return value[t.full, budget]


def numerical(folder, write=False, weights=False, double=False, verilog=False):
    from .bounds import LIMITED, MODELS, TRAINED, table
    from .handoff import cache_bank, tree
    from .twins import panels

    records, summary, data = [], {}, {}
    for name, (b, labels, _) in CASES.items():
        combined = joint(b, labels)
        store(folder, f"null-{name}", panels(combined, verilog), write)
        t, u = arms(combined)
        entry = {
            "n": t.n,
            "m": t.m,
            "columns": list(combined.columns),
            "first_difference": compare(t, u, b),
        }
        for tag, arm in (("left", t), ("right", u)):
            planner = Oracle(arm)
            result = planner.value(b).solved, planner.fixed(b)[0]
            if tag == "left":
                entry["adaptive"], entry["fixed"] = result
            else:
                ensure((entry["adaptive"], entry["fixed"]) == result, "optimal values differ")
            data[name, tag] = (arm, tree(arm, budget=b))
        summary[name] = entry
    index = {(key, k): v for key, (_, bank) in data.items() for k, v in bank.items()}
    code, logits = cache_bank(folder, index, write, weights, name="null")
    for name, (b, _, target) in CASES.items():
        changes = 0
        for actor, y, limited, trained in zip(MODELS, logits, LIMITED, TRAINED, strict=True):
            row = {"case": name, "policy": actor}
            for tag in ("left", "right"):
                values = evaluate(*data[name, tag], b, y, code, int(limited))
                for key, v in zip(("direct", "min", "max"), values, strict=True):
                    row[tag + "_" + key] = v
            if actor == target:
                ensure(
                    all(
                        row[t + "_min"] == row[t + "_direct"] == row[t + "_max"]
                        for t in ("left", "right")
                    )
                    and row["left_direct"] != row["right_direct"],
                    "fragile direct example",
                )
                summary[name]["witness"] = row
            changes += int(trained and row["left_direct"] != row["right_direct"])
            records.append(row)
        summary[name]["trained_differences"] = changes
    table(records, folder / "null.csv", write)
    if double or weights:
        import numpy as np

        from tools.check_census import RESULTS

        from .replay import binary64

        inventory = json.loads((RESULTS / "audit/provenance/ledger.json").read_text())["inputs"]
        with np.load(folder / "null.npz", allow_pickle=False) as raw:
            for _, _, actor in CASES.values():
                if actor:
                    y = binary64(raw["bank"], actor, inventory)
                    ensure(np.abs(y - logits[MODELS.index(actor)]).max() < 0.001, "numerical drift")
    store(folder, "null", summary, write)
    return summary


def store(folder, stem, content, write):
    path = folder / (stem + ".json")
    if write:
        with path.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(content, indent=2) + "\n")
    else:
        ensure(json.loads(path.read_text()) == json.loads(json.dumps(content)), f"changed {stem}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path)
    p.add_argument("--proof", action="store_true")
    p.add_argument("--weights", action="store_true")
    p.add_argument("--verilog", action="store_true")
    p.add_argument("--double", action="store_true")
    args = p.parse_args()
    folder = args.write or EVIDENCE
    if args.write:
        folder.mkdir(parents=True, exist_ok=True)
    checks = proof()
    store(folder, "null-proof", checks, bool(args.write))
    if not args.proof:
        checks = numerical(folder, bool(args.write), args.weights, args.double, args.verilog)
    print(json.dumps(checks, indent=2))
