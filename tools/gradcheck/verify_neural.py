"""Compare the four-menu archive against independent parameter derivatives."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools import check_contexts as reference
from .exact import MENUS, check, words

ROOT = Path(__file__).resolve().parents[2]
ORDER = ("1032", "2301", "3210", "1230", "1302", "2031", "2310", "3012", "3201")
METRICS = ("reward", "joint", "a", "b", "diagonal", "reciprocal", "variance", "relative_change")
FAMILIES = ("smol", "smol_init", "smol_standard")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(left, right, label):
    check(np.allclose(left, right, rtol=1e-8, atol=1e-9), label)
    return float(np.max(np.abs(left - right)))


def table(path, columns):
    with path.open() as f:
        lines = list(csv.DictReader(f))
    indexed = {tuple(row[c] for c in columns): row for row in lines}
    check(len(indexed) == len(lines), f"duplicate table entries at {path}")
    return indexed


def geometry(z):
    """Check the row maps and exhaust all legal histories independently."""
    x, a, p, truth = (z[k] for k in ("features", "choices", "paths", "truth"))
    check(x.shape == (44, 34) and x.dtype == np.float32, "feature shape")
    check(truth.shape == (4, 16), "row identities")
    check(a.shape == (147, 3) and p.shape == (412, 4), "graph counts")
    check(all(np.issubdtype(t.dtype, np.integer) for t in (truth, a, p)), "integer geometry")
    check(len(np.unique(x, axis=0)) == 44, "feature collision")
    basis = list(words(2, 0))
    for i in range(4):
        for j, w in enumerate(words(2, i)):
            if i & 2 and ((w >> 2) ^ (w >> 3)) & 1:
                w ^= 12
            check(truth[i, j] == basis.index(w ^ (i & 1)), "unaligned menu")
    leaves = set()
    actions = {}
    nodes = {}
    states = {}
    visited = 0
    for terminal, *ids in p.tolist():
        check(0 < terminal < (1 << 16), "invalid terminal")
        anchor_bit = terminal & -terminal
        live = 65535
        steps = []
        for d, transition in enumerate(ids):
            if live.bit_count() == 1:
                check(transition == -1, "purchase after solution")
                continue
            check(0 <= transition < len(a), "transition number")
            node, j, ix = map(int, a[transition])
            check(0 <= ix < len(x) and 0 <= j < 5, "unknown action or feature")
            state = (live, 3 - d)
            check(nodes.setdefault(state, node) == node, "split state")
            check(states.setdefault(node, state) == state, "merged state")
            check(actions.setdefault((state, j), transition) == transition, "duplicate action")
            split = live & MENUS[0][j]
            check(0 < split < live, "uninformative action")
            for role, menu in enumerate(MENUS):
                subject = sum(1 << r for r in range(16) if live >> int(truth[role, r]) & 1)
                test = 5 - j if role & 2 and j in (2, 3) else j
                actual = reference.features(menu, subject, 3 - d)[test]
                check(np.array_equal(actual, x[ix]), "transformed feature mismatch")
                visited += 1
            steps.append(j)
            live = split if split & anchor_bit else live ^ split
        check(live == terminal, "leaf membership")
        leaves.add((live, tuple(steps)))
    expected = set()
    todo = [(65535, ())]
    while todo:
        live, path = todo.pop()
        if live.bit_count() == 1 or len(path) == 3:
            expected.add((live, path))
        else:
            for j, col in enumerate(MENUS[0]):
                if 0 < (col & live) < live:
                    todo.extend([(live & col, (*path, j)), (live & ~col, (*path, j))])
    check(len(leaves) == len(p) and leaves == expected, "history coverage")
    check(len(actions) == len(a), "unreachable transition")
    check(set(states) == set(range(len(nodes))), "state names")
    return dict(
        states=len(nodes),
        choices=len(actions),
        features=len(x),
        paths=len(leaves),
        input_comparisons=visited,
    )


def assignment_laws(rows):
    """Endpoint variance contrasts at fixed XOR2 probability q.

    Disjoint assignments are XOR2, XOR3 and two directed four-cycles.
    With shared directed-edge marginals they have weights q-t, 1-q-t, t, t.
    """
    ids = ("2301", "3210", "2310", "3201")
    v = np.array([rows[ORDER.index(k), -1] for k in ids])
    for i in range(4):
        first, second, cycle, inverse = [int(rule[i]) for rule in ids]
        check({first, second} == {cycle, inverse} == {i ^ 2, i ^ 3}, "unequal directed marginals")

    def endpoints(q):
        t = min(q, 1 - q)
        return np.array([[q, 1 - q, 0, 0], [q - t, 1 - q - t, t, t]]) @ v

    portions = []
    for lo, hi in ((0, 0.5), (0.5, 1)):
        cuts = [lo, hi]
        for u, w in zip(endpoints(lo), endpoints(hi), strict=True):
            if u * w < 0:
                cuts.append(lo + (hi - lo) * u / (u - w))
        cuts.sort()
        for a, b in zip(cuts, cuts[1:]):
            if np.prod(endpoints((a + b) / 2)) < 0:
                if portions and a == portions[-1][1] and np.prod(endpoints(a)) < 0:
                    portions[-1] = (portions[-1][0], b)
                else:
                    portions.append((a, b))
    return dict(at_three_quarters=endpoints(0.75).tolist(), sign_intervals=portions)


def marginal_check(mix, rows, output):
    """Compare the post hoc fixed-marginal intervals with the independently integrated curves."""
    intervals = mix["sign_intervals"]
    check(len(intervals) == int(output["components"]), "wrong number of sign intervals")
    left, right = (np.fromstring(output[k], sep=" ") for k in ("lo", "hi"))
    check(len(left) == len(right) == len(intervals), "bad interval dimensions")
    if len(intervals):
        close(np.column_stack((left, right)), np.array(intervals), "sign region differs")
    for law, value in zip(("reciprocal", "directed"), mix["at_three_quarters"], strict=True):
        close(float(output[law]), value, "mixed contrast " + law)
    # Explicit empirical assignment lists at q=.75. Mean, reward product,
    # reference variance, slope and diagonal must all agree.
    treatment = np.array([1, 1, 1, 2])
    comparator = np.array([1, 1, 6, 8])
    pair = rows[treatment].mean(axis=0)
    cycle = rows[comparator].mean(axis=0)
    close(pair[:5], cycle[:5], "changed directed contribution")
    close(float(output["joint"]), pair[1], "joint reward probability")
    close(float(output["baseline"]), pair[2], "wrong variance reference")
    close(pair[6] - cycle[6], 0.25 * (pair[5] - cycle[5]), "nonreciprocal change")
    return dict(
        shared_joint=float(pair[1]), difference_due_to_reciprocity=float((pair[5] - cycle[5]) / 4)
    )


def audit(folder, cache, seeds=None):
    reference.load_numeric()
    code = digest(Path(__file__).with_name("neural.py"))
    module = digest(Path(reference.__file__))
    with np.load(folder / "geometry.npz", allow_pickle=False) as graph:
        graph_info = geometry(graph)
        inputs = graph["features"]
    original = table(folder / "permutation.csv", ("policy", "seed", "permutation"))
    summary = table(folder / "summary.csv", ("policy", "pairing"))
    margins = table(folder / "marginals.csv", ("policy", "seed"))
    check(
        len(original) == 324 and len(summary) == 12 and len(margins) == 36,
        "incomplete published results",
    )
    subset = seeds is not None
    seeds = reference.SEEDS if seeds is None else tuple(seeds)
    check(len(seeds) == len(set(seeds)), "non-unique seeds")
    max_error = {"logit": 0.0, "gram": 0.0, **{m: 0.0 for m in METRICS}}
    records = {}
    groups = ("xor1", "xor2", "xor3", "cycle")
    stats = []
    reversals = []
    matched = []
    for family in FAMILIES:
        series = []
        for seed in seeds:
            key = f"{family}-{seed}"
            file = folder / (key + ".npz")
            file_hash = digest(file)
            with (
                np.load(cache / file.name, allow_pickle=False) as v,
                np.load(file, allow_pickle=False) as f,
            ):
                check(
                    v["model"].item() == key
                    and v["code"].item() == code
                    and v["features_impl"].item() == module,
                    "replay identity",
                )
                check(f["policy"].item() == f"{family}:{seed}", "archive identity")
                points = {tuple(row): j for j, row in enumerate(v["features"])}
                check(len(points) == len(inputs) == len(v["features"]), "feature count")
                ix = np.array([points[tuple(row)] for row in inputs])
                for name, observed, target in (
                    ("logit", f["logits"], v["logits"][ix]),
                    ("gram", f["kernel"], v["kernel"][np.ix_(ix, ix)]),
                ):
                    check(observed.shape == target.shape, name + " shape")
                    delta = close(observed, target, name)
                    max_error[name] = max(max_error[name], delta)
                check(f["errors"].shape == (4,) and np.max(f["errors"]) < 1e-9, "path audit")
                rows = v["moments"]
                path_error = np.max(f["errors"])
            check(rows.shape == (9, 8), "moment shape")
            for j, codeword in enumerate(ORDER):
                r = original[family, str(seed), codeword]
                check(r["sha256"] == file_hash, "stale result")
                check(float(r["max_error"]) == path_error, "path audit mismatch")
                check(r["group"] == groups[min(j, 3)], "incorrect pairing")
                if j >= 3:
                    reverse = "".join(str(codeword.index(k)) for k in "0123")
                    close(rows[j], rows[ORDER.index(reverse)], "cycle reverse")
                    check(rows[j, 5] == 0.0, "cycle cross term")
                for field, number in zip(METRICS, rows[j], strict=True):
                    delta = close(float(r[field]), number, f"{key}: {field} differs")
                    max_error[field] = max(max_error[field], delta)
            if rows[1, -1] * rows[2, -1] < 0:
                reversals.append(
                    dict(
                        policy=family,
                        seed=seed,
                        xor2=rows[1, -1],
                        xor3=rows[2, -1],
                        joint2=rows[1, 1],
                        joint3=rows[2, 1],
                    )
                )
            mix = assignment_laws(rows)
            comparisons = marginal_check(mix, rows, margins[family, str(seed)])
            if mix["sign_intervals"]:
                matched.append(dict(policy=family, seed=seed, **mix, **comparisons))
            series.append([*rows[:3, -1], rows[3:, -1].mean()])
            records[key] = file_hash
        for name, vector in zip(groups, np.array(series).T, strict=True):
            values = dict(
                relative_change=vector.mean(),
                low=vector.min(),
                high=vector.max(),
                reduced=int(np.count_nonzero(vector < 0)),
                disjoint_reversals=sum(q["policy"] == family for q in reversals),
            )
            if not subset:
                r = summary[family, name]
                check(int(r["seeds"]) == len(seeds), "seed count")
                for k, value in values.items():
                    close(float(r[k]), value, "summary " + k)
            stats.append(dict(policy=family, pairing=name, **values))
    return dict(
        complete=not subset,
        geometry=graph_info,
        seeds=seeds,
        checkpoints=len(records),
        assignments=len(records) * 9,
        max_abs_error=max_error,
        reversals=reversals,
        fixed_marginals=matched,
        summary=stats,
        archive=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT / "results/quartet")
    p.add_argument("--seeds", type=int, nargs="+", choices=reference.SEEDS)
    a = p.parse_args()
    print(json.dumps(audit(a.folder, a.cache, a.seeds), indent=2))


if __name__ == "__main__":
    main()
