"""Classify row-specific failures on the main evaluation archives. See COVERAGE.md."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from probefork import Table, check_coverage, coverage_proof
from probefork.diagnostics import STATUS
from . import provenance, stats
from .catalog import records
from .merge import load, write_npz
from .variance import write


def require(condition, what):
    if not condition:
        raise ValueError(what)


def reachable(t, proof):
    """Union of solvable rows across all available next experiments."""
    levels = {}
    for key in proof["nodes"]:
        mask, h = map(int, key.split("/"))
        levels.setdefault(h, {})[mask] = 0
    for h, group in sorted(levels.items()):
        for live in group:
            js = t.splitters(live)
            if not js:
                group[live] = live
            elif h:
                for j in js:
                    yes = t.columns[j] & live
                    group[live] |= levels[h - 1][yes] | levels[h - 1][live ^ yes]
    return levels


def attribute(t, trace, live, rows, levels):
    """Return -1 on resolution, 0 if blocked initially, 1..b on loss, b+1 at stop."""
    k, n, b = trace.shape
    solved = np.array([next(c for c in t.blocks if c >> i & 1) for i in range(n)], np.uint32)
    cols = np.array(t.columns, np.uint32)
    stage = np.full((k, n), -1, np.int8)
    stage[:, [r["status"] == "impossible" for r in rows]] = 0
    mask = np.full((k, n), t.full, np.uint32)
    row = np.arange(n, dtype=np.uint32)
    for j, a in enumerate(trace.transpose(2, 0, 1), 1):
        active = a >= 0
        if not active.any():
            break
        cut = cols[np.maximum(a, 0)]
        branch = np.where((cut >> row) & 1, cut, cut ^ t.full)
        mask = np.where(active, mask & branch, mask)
        layer = levels[b - j]
        keys = np.array(sorted(layer), np.uint32)
        possible = np.array([layer[int(v)] for v in keys], np.uint32)
        where = np.searchsorted(keys, mask[active])
        require(np.array_equal(keys[where], mask[active]), "unreachable child mask")
        lost = np.zeros_like(active)
        lost[active] = ((possible[where] >> np.nonzero(active)[1].astype(np.uint32)) & 1) == 0
        stage[lost & (stage < 0)] = j
    require(np.array_equal(mask, live), "terminal survivor mismatch")
    success = mask == solved
    require(not np.any((stage >= 0) & success), "certified after becoming impossible")
    stage[~success & (stage < 0)] = b + 1
    require(not np.any(((trace >= 0).sum(-1) == b) & (stage == b + 1)), "loss after horizon")
    return stage


def case(panel, i, record, arm, budget):
    t = Table(record["n"], tuple(map(int, panel["columns"][i])))
    cert = coverage_proof(t, budget)
    require(check_coverage(t, budget, cert), "invalid proof")
    result = cert["result"]
    rows = result["rows"]
    expected = record["arms"][arm]
    require(result["optimum"] == expected["count"] == panel["q"][i, 0], "optimum disagreement")
    require([r["minimum_tests"] for r in rows] == expected["min_depth"], "minimum depth mismatch")
    table = reachable(t, cert["optimality"])
    require(
        sum(1 << r["row"] for r in rows if r["minimum_tests"] is not None) == table[budget][t.full],
        "inconsistent reachability",
    )
    stage = attribute(t, panel["traces"][:, i], panel["live"][:, i], rows, table)
    point = lambda k: np.array([r[k] if r[k] is not None else -1 for r in rows], np.int8)
    solve, miss = point("solve_loss"), point("miss_loss")
    price = np.where(stage < 0, solve, miss)
    require((price >= 0).all(), "infeasible constraint")
    regret = result["optimum"] - (stage < 0).sum(1)
    require((price <= regret[:, None]).all(), "single-row bound exceeds total regret")
    kind = np.array([STATUS.index(r["status"]) for r in rows], np.int8)
    return dict(
        status=kind, depth=point("minimum_tests"), solve_loss=solve, miss_loss=miss, first=stage
    )


def archive(folder, original, name, budget, arm, ref):
    file = f"{name}-{budget}-{arm}.npz"
    data = load(original / "paths" / file)
    require(list(data["ids"]) == [r["id"] for r in ref], "catalog changed")
    parts = [case(data, i, r, arm, budget) for i, r in enumerate(ref)]
    out = {k: np.stack([x[k] for x in parts], axis=int(k == "first")) for k in parts[0]}
    write_npz(
        folder / "data" / file, ids=data["ids"], names=data["names"], states=np.array(STATUS), **out
    )


def collect(folder, original, *, resume):
    run, spec = provenance.design()
    for name, cfg in spec.items():
        raw = list(records(original / "oracles" / f"{name}-34.jsonl.gz"))
        for b in run["horizons"]:
            ref = [r for r in raw if r["budget"] == b]
            require(len(ref) == cfg["count"], "incomplete reference census")
            for arm in provenance.arms(cfg):
                label = f"{name}-{b}-{arm}.npz"
                if resume and (folder / "data" / label).exists():
                    print("Using completed file", label, flush=True)
                    continue
                start = time.process_time()
                archive(folder, original, name, b, arm, ref)
                print(label, round(time.process_time() - start, 3), "CPU s", flush=True)


def summarize(folder, original):
    run, spec = provenance.design()
    totals = Counter()
    breakdown = []
    panel_rows = []

    def count(name, b, side, names, metrics):
        for label, ix in stats.groups(names).items():
            row = dict(cohort=name, budget=b, arm=side, policy=label)
            row.update({key: int(v[ix].sum()) for key, v in metrics.items()})
            breakdown.append(row)

    for name, cfg in spec.items():
        joined = Counter()
        for b in run["horizons"]:
            for arm in provenance.arms(cfg):
                file = f"{name}-{b}-{arm}.npz"
                fresh = load(folder / "data" / file)
                main = load(original / "paths" / file)
                require(fresh["states"].tolist() == list(STATUS), "invalid classes")
                for key in ("names", "ids"):
                    require(np.array_equal(fresh[key], main[key]), "archive identities differ")
                s = fresh["first"]
                states = fresh["status"][None, :, :]
                k, p, n = s.shape
                require(np.array_equal(s < 0, main["live"] == main["cell"]), "different decisions")
                require(s.min() >= -1 and s.max() <= b + 1, "unknown stage")
                require(np.array_equal(fresh["depth"] == -1, states[0] == 0), "invalid depth")
                require(
                    np.array_equal(fresh["solve_loss"] == -1, states[0] == 0), "invalid constraint"
                )
                require(
                    np.array_equal(fresh["solve_loss"] > 0, states[0] == 1), "invalid sacrifice"
                )
                require(
                    np.array_equal(fresh["miss_loss"] != 0, states[0] == 3), "invalid obligation"
                )
                require(
                    np.array_equal(s == 0, np.broadcast_to(states == 0, s.shape)),
                    "wrong attribution",
                )
                volume = Counter(
                    episodes=s.size,
                    certificates=int((s < 0).sum()),
                    measurements=int((main["traces"] >= 0).sum()),
                    menus=p,
                )
                totals.update(volume)
                panel_rows.append(
                    dict(
                        cohort=name,
                        budget=b,
                        arm=arm,
                        menus=p,
                        rows=n * p,
                        optimum=int(main["q"][:, 0].sum()),
                        **{v: int((states == i).sum()) for i, v in enumerate(STATUS)},
                    )
                )
                metrics = Counter()
                metrics["episodes"] = np.full(k, p * n)
                for i, label in enumerate(STATUS):
                    metrics[f"solved_{label}"] = ((states == i) & (s < 0)).sum((1, 2))
                    metrics[f"missed_{label}"] = ((states == i) & (s >= 0)).sum((1, 2))
                for step in range(1, 5):
                    metrics[f"lost_at_{step}"] = (
                        (s == step).sum((1, 2)) if step <= b else np.zeros(k, int)
                    )
                metrics["stopped_early"] = (s == b + 1).sum((1, 2))
                require(
                    np.array_equal(
                        sum(metrics[f"missed_{key}"] for key in STATUS[1:]),
                        sum(metrics[f"lost_at_{j}"] for j in range(1, 5))
                        + metrics["stopped_early"],
                    ),
                    "missing stage",
                )
                count(name, b, arm, fresh["names"], metrics)
                if arm in ("left", "right", "random"):
                    joined.update(metrics)
        count(name, "both", "study", fresh["names"], joined)
    require(
        (totals["episodes"], totals["certificates"], totals["measurements"])
        == (29203456, 18215312, 97174717),
        "incorrect release totals",
    )
    write(panel_rows, folder / "classification.csv")
    write(breakdown, folder / "breakdown.csv")
    print(dict(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--original", type=Path, default=Path("results"))
    q = parser.add_mutually_exclusive_group()
    q.add_argument("--resume", action="store_true", help="reuse complete local panels you trust")
    q.add_argument(
        "--tables-only", action="store_true", help="check outputs against archived paths"
    )
    args = parser.parse_args()
    provenance.verify(args.original)
    if not args.tables_only:
        collect(args.folder, args.original, resume=args.resume)
    summarize(args.folder, args.original)


if __name__ == "__main__":
    main()
