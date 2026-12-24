"""Matched null interventions for certification at budgets three and four.

The two added probes resolve the same old alias pair. Every labelled
distribution through the budget agrees. Check the actual choice at the
all-zero prefix of an optimal strategy and the unforced direct policy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from pathlib import Path

from probefork import Oracle, Table
from probefork.realize import realize

from .bounds import EVIDENCE, LIMITED, MODELS, TRAINED, table
from .examples import gain
from .handoff import cache_bank, tree
from .model import ensure


@dataclass(frozen=True)
class Pair:
    name: str
    d: int
    words: tuple[int, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    anchor: tuple[int, int]
    witness: str
    clone: bool
    direct_witness: str


CASES = (
    Pair(
        "three", 2, (1, 2, 5, 6, 8), (1, 2), (2, 5), (2, 2), "smol:179", False, "smol_ordinary:251"
    ),
    Pair("three_clone", 2, (1, 2, 5, 6, 8), (5, 6), (2, 6), (2, 0), "grid:179", True, "smol:239"),
    Pair("four_clone", 3, (0, 1, 6, 7, 8), (1, 7), (6, 7), (6, 10), "smol:179", True, "smol:191"),
)


def family(spec):
    """Construct the old columns followed by two upgrades and a control."""
    d = spec.d
    rows = []
    for y in spec.words:
        a, b = int(y in spec.left), int(y in spec.right)
        for p in range(2 if a == b else (1 << d)):
            invert = p.bit_count() % 2 if a != b else 0
            rows.append(p | (y << d) | ((a ^ invert) << (d + 4)) | ((b ^ invert) << (d + 5)))
    p, y = spec.anchor
    rows.extend(p | (y << d) | (e << (d + 4)) | (e << (d + 5)) for e in (0, 1))
    masks = tuple(sum(((w >> j) & 1) << i for i, w in enumerate(rows)) for j in range(d + 6))
    # The last two rows are the sole old alias pair. Select an equally
    # prevalent control that leaves this pair together.
    return Table(len(rows), (*masks, (1 << masks[-1].bit_count()) - 1))


def panels(joint, verilog=False):
    """Rebuild the strict physical families and check all response bits."""
    from tools import optical_replay, verilog_replay

    result = {}
    for name in ("aperture", "circuit"):
        fam = realize(joint, name)
        desc = fam.as_dict()
        result[name] = desc
        if name == "aperture":
            for panel in (fam.base, fam.left, fam.right, fam.control):
                rows = optical_replay.replay(panel.as_dict())
                ensure(rows == [list(x) for x in panel.compile().rows()], "optical mismatch")
        elif verilog:
            for arm, rows in verilog_replay.replay_family(desc).items():
                expected = getattr(fam, arm).compile()
                ensure(rows == [list(x) for x in expected.rows()], "Verilog mismatch")
    return result


def compare(a, b, spec):
    """Check every subset law, each optimal value, and the prescribed prefix."""
    from tools.optical_replay import solve

    d = spec.d
    ensure(a.columns[:-1] == b.columns[:-1], "old table mismatch")
    old = Table(a.n, a.columns[:-1])
    ensure(len(old.blocks) == a.n - 1 and len(a.blocks) == len(b.blocks) == a.n, "refinement")
    first, changed = None, Counter()
    lists = a.rows(), b.rows()
    for k in range(a.m + 1):
        for subset in combinations(range(a.m), k):
            x, y = [Counter(tuple(r[j] for j in subset) for r in rows) for rows in lists]
            ensure(sorted(x.values()) == sorted(y.values()), "fixed profile difference")
            if x != y:
                changed[str(k)] += 1
                if first is None:
                    first = subset
    ensure(first and len(first) == d + 2, "wrong labelled matching order")
    sol = [solve(rows, d + 1) for rows in lists]
    ensure(sol[0] == sol[1], "root counts or classes changed")
    fixed = []
    gains = []
    for t in (a, b):
        oracle = Oracle(t)
        fixed.append(oracle.fixed(d + 1)[0])
        ensure(oracle.value(d + 1).solved == sol[0]["optimum"], "planner disagreement")
        for p in range(1 << d):
            s = t.survivors(tuple((j, (p >> j) & 1) for j in range(d)))
            if p == 0:
                values = [gain(t, s, j) for j in t.splitters(s)]
                ensure(s.bit_count() == 5 and values == [0, 0, 0, 1, 0], "changed subproblem")
                ensure(
                    any((x & s) == (t.columns[-1] & s) for x in t.columns[d:-1]) == spec.clone,
                    "unexpected clone",
                )
            if len(gains) <= p:
                gains.append([])
            gains[p].append(max(gain(t, s, j) for j in t.splitters(s)))
    ensure(fixed[0] == fixed[1], "fixed optimum changed")
    ensure(all(x == y for x, y in gains), "conditional optima differ")
    ensure(sum(x for x, _ in gains) == sol[0]["optimum"], "prefix loses count")
    return {
        "first": list(first),
        "differing_subsets_by_size": dict(changed),
        "fixed": fixed[0],
        "adaptive": sol[0]["optimum"],
        "roots": sol[0]["root_counts"],
        "prefix_values": [x for x, _ in gains],
        "gains_at_zero": values,
    }


def assess(t, states, d, code, y, limited):
    def prediction(s, h):
        return {j: float(y[code[u[int(limited)]]]) for j, u in states[s, h].items()}

    @cache
    def direct(s, h):
        # The first count uses lowest-index priority. The other two bound
        # every priority under a 0.001 perturbation of each action score.
        if s in t.blocks:
            return (s.bit_count(),) * 3
        if h == 0:
            return (0, 0, 0)
        scores = prediction(s, h)
        best = max(scores, key=scores.get)
        alternatives = {}
        for j, v in scores.items():
            if scores[best] - v <= 0.002:
                a = s & t.columns[j]
                low, high = direct(a, h - 1), direct(s ^ a, h - 1)
                alternatives[j] = tuple(x + y for x, y in zip(low, high, strict=True))
        return (
            alternatives[best][0],
            min(entry[1] for entry in alternatives.values()),
            max(entry[2] for entry in alternatives.values()),
        )

    live = t.survivors(tuple((j, 0) for j in range(d)))
    predictions = prediction(live, 1)
    gap = predictions[d + 3] - max(v for j, v in predictions.items() if j != d + 3)
    direct_count, low, high = direct(t.full, d + 1)
    direct.cache_clear()
    return {
        "gap": gap,
        "choice": max(predictions, key=predictions.get),
        "direct": direct_count,
        "low": low,
        "high": high,
    }


def trace(t, states, case, code, y, tag):
    """Store visited decisions and the local losses of an unforced policy."""
    oracle = Oracle(t)
    path = []

    def walk(s, h, prefix):
        if not h or s in t.blocks:
            return
        values = {j: float(y[code[v[0]]]) for j, v in states[s, h].items()}
        best = max(values, key=values.get)
        rivals = [v for j, v in values.items() if j != best]
        path.append(
            {
                "pair": case.name,
                "arm": tag,
                "policy": case.direct_witness,
                "history": prefix,
                "survivors": s,
                "action": best,
                "logit": values[best],
                "lead": values[best] - max(rivals) if rivals else "",
                "loss": oracle.value(h, s).solved - oracle.q(h, s)[best].solved,
            }
        )
        a = s & t.columns[best]
        walk(s ^ a, h - 1, f"{prefix}{best}0")
        walk(a, h - 1, f"{prefix}{best}1")

    walk(t.full, case.d + 1, "")
    return path


def audit(folder=EVIDENCE, *, write=False, weights=False, verilog=False, double=False):
    rows, output, inputs, paths = [], {}, {}, []
    for case in CASES:
        t = family(case)
        family_path = folder / f"twins-{case.name}.json"
        saved = panels(t, verilog)
        if write:
            with family_path.open("x", encoding="utf8") as stream:
                stream.write(json.dumps(saved, separators=(",", ":")) + "\n")
        else:
            ensure(json.loads(family_path.read_text()) == saved, "wrong physical pair")
        a, b = [Table(t.n, (*t.columns[:-3], col)) for col in t.columns[-3:-1]]
        info = compare(a, b, case)
        info["columns"] = list(t.columns)
        output[case.name] = info
        for tag, arm in zip(("left", "right"), (a, b), strict=True):
            inputs[case.name, tag] = arm, tree(arm, budget=case.d + 1)
    index = {(key, k): v for key, (_, bank) in inputs.items() for k, v in bank.items()}
    code, logits = cache_bank(folder, index, write, weights, name="twins")
    for case in CASES:
        info = output[case.name]
        changes = 0
        for name, y, limited, trained in zip(MODELS, logits, LIMITED, TRAINED, strict=True):
            row = {"pair": case.name, "policy": name}
            for tag in ("left", "right"):
                t, states = inputs[case.name, tag]
                result = assess(t, states, case.d, code, y, limited)
                row.update({f"{tag}_{k}": v for k, v in result.items()})
            rows.append(row)
            if name == case.witness:
                ensure(row["left_gap"] > 0 > row["right_gap"], "lost strict reversal")
                info.update(row)
            if name == case.direct_witness:
                ensure(not limited, "unexpected restricted policy")
                for tag in ("left", "right"):
                    bound = row[f"{tag}_direct"]
                    ensure(row[f"{tag}_low"] == bound == row[f"{tag}_high"], "fragile direct count")
                    path = trace(*inputs[case.name, tag], case, code, y, tag)
                    ensure(
                        info["adaptive"] - sum(x["loss"] for x in path) == bound, "incorrect trace"
                    )
                    paths.extend(path)
                ensure(row["left_direct"] != row["right_direct"], "missing direct difference")
                info["direct_example"] = row
            if trained:
                changes += int(row["left_direct"] != row["right_direct"])
        info["trained_direct_changes"] = changes
    table(rows, folder / "twins.csv", write)
    table(paths, folder / "decisions.csv", write)
    path = folder / "twins.json"
    if write:
        with path.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(output, indent=2) + "\n")
    else:
        ensure(json.loads(path.read_text()) == output, "changed match")
    if double or weights:
        import numpy as np

        from tools.check_census import RESULTS

        from .replay import binary64

        files = json.loads((RESULTS / "audit/provenance/ledger.json").read_text())["inputs"]
        with np.load(folder / "twins.npz", allow_pickle=False) as source:
            for label in {c.witness for c in CASES} | {c.direct_witness for c in CASES}:
                other = binary64(source["bank"], label, files)
                err = float(np.abs(other - logits[MODELS.index(label)]).max())
                ensure(err < 0.001, "unexpected precision sensitivity")
                for case in CASES:
                    if case.witness == label:
                        info = output[case.name]
                        ensure(min(info["left_gap"], -info["right_gap"]) > 2 * err, "near tie")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--verilog", action="store_true")
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
    result = audit(
        args.write or EVIDENCE,
        write=bool(args.write),
        weights=args.weights,
        double=args.double,
        verilog=args.verilog,
    )
    print(json.dumps(result, indent=2))
