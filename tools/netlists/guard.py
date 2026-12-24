"""A frozen-tree intervention with one calibrated measurement. See GUARD.md."""

from __future__ import annotations

import gzip
import json

import numpy as np

from .controller import LastCheck
from .devices import PEER, require
from .systems import COUNTS, ROLES, cases, pack
from .tables import SEEDS, average, first, groups, read_archive, replay, save_rows


def simulate(models, paths):
    """Replay the 17-row interaction, using only the current live set to choose."""
    k, p, n, budget = paths.shape
    marker = 1 << n
    full = 2 * marker - 1
    proposed = paths.astype(np.int32)
    columns = np.asarray([m.augmented.columns for m in models], np.int32)
    t = np.arange(n + 1)
    selectors = np.arange(k)[:, None, None]
    menus = np.arange(p)[None, :, None]
    live = np.full((k, p, n + 1), full, np.int32)
    stop = np.zeros_like(live, bool)
    cost = np.zeros_like(live)
    used = np.zeros_like(live, bool)
    for d in range(budget):
        # Any nominal survivor shares the history and must take the same
        # next action. There is no peeking at which row is being tested.
        require(not np.any((live == marker) & ~stop), "rival identified before a check")
        action = proposed[selectors, menus, first(live).clip(max=n - 1), d]
        check = (~stop) & ((live & marker) != 0) & ((action < 0) | (d == budget - 1))
        act = np.where(check, 7, np.where(stop, -1, action))
        active = act >= 0
        yes = columns[menus, act]
        keep = np.where((yes >> t) & 1, yes, full ^ yes)
        after = np.where(active, live & keep, live)
        require(
            not (active & (after == live)).any() and (after > 0).all(), "invalid augmented action"
        )
        used |= check
        stop |= ~active | check
        cost += active
        live = after
    require((live[:, :, n] == marker).all() and used[:, :, n].all(), "rival check missing")
    require((live[:, :, :n] < marker).all() and (cost <= budget).all(), "guard failed")
    return live[:, :, :n], used[:, :, :n], cost


def grade(data, tasks, references):
    """Compare the full intervention to a second formula using one original node."""
    from probefork import Table

    indices = [j for j, (r, side) in enumerate(tasks) if r["capability"]]
    names = data["ids"][indices]
    paths = data["traces"][:, indices]
    _, _, n, budget = paths.shape
    selected = [tasks[j] for j in indices]
    models = [
        LastCheck(Table(n, r["columns"][side]), r["peer"][side], r["capability"]["bit"])
        for r, side in selected
    ]
    plan = [references[key, budget] for key in names]
    require([r["id"] + "/" + side for r, side in selected] == names.tolist(), "mismatched cases")
    # Approach one. Carry 17-row survivor sets through the interaction.
    guarded, checked, cost = simulate(models, paths)
    # Approach two. Only the rival-compatible prefix needs modification.
    before = data["columns"][indices]
    peer = np.asarray([m.rival for m in models], np.int8)
    _, prefix, spent = replay(before, paths[:, :, :, :-1], peer)
    final, same, _ = replay(before, paths, peer)
    target = data["cell"][indices]
    reached = ((prefix[:, :, None] >> np.arange(n)) & 1) != 0
    overlap = ((same[:, :, None] >> np.arange(n)) & 1) != 0
    expected = np.where(reached, prefix[:, :, None], final)
    original_tests = (paths >= 0).sum(-1)
    require(
        np.array_equal(guarded, expected) and np.array_equal(checked, reached),
        "intervention changed more than the compatible prefix",
    )
    require(
        np.array_equal(cost[:, :, n], spent + 1)
        and np.array_equal(
            cost[:, :, :n], np.where(reached, spent[:, :, None] + 1, original_tests)
        ),
        "intervention purchase count disagrees",
    )
    require((same & prefix == same).all() and (same > 0).all(), "reader-only detected rival")
    closed = final == target
    reader = closed & ~overlap
    success = guarded == target
    forced = np.array([r["forced"] for r in plan])
    opt = np.array([r["sentinel"]["z"] for r in plan])
    weights = [sorted([x.bit_count() for x in m.nominal.blocks], reverse=True) for m in models]
    bound = np.asarray([sum(w[:2]) for w in weights])
    lost = closed.sum(-1) - success.sum(-1)
    require((lost >= 0).all() and (lost <= bound).all(), "two-class loss violation")
    require((success.sum(-1) <= opt).all() and (forced <= opt).all(), "infeasible checked score")
    reports = [
        dict(
            id=str(key),
            budget=budget,
            prefix=prefix[:, j].tolist(),
            rival_tests=cost[:, j, n].tolist(),
        )
        for j, key in enumerate(names)
    ]
    scores = dict(
        closed=closed.mean(-1),
        reader=reader.mean(-1),
        guard=success.mean(-1),
        detector_first=np.broadcast_to(forced / n, lost.shape),
        optimum=np.broadcast_to(opt / n, lost.shape),
        check_rate=checked.mean(-1),
        guard_tests=cost[:, :, :n].mean(-1),
        rival_tests=cost[:, :, n],
        original_tests=original_tests.mean(-1),
    )
    return reports, {
        mode: {
            k: v[:, [r["regime"] == mode for r, side in selected]].mean(1)
            for k, v in scores.items()
        }
        for mode in COUNTS
    }


def contrast(mode, rates, roster):
    rng = np.random.default_rng(81281)
    order = rng.integers(len(SEEDS), size=(10_000, len(SEEDS)))
    idx = roster["smol"]
    comparisons = {
        k: v[idx]
        for k, v in rates.items()
        if k in ("closed", "reader", "detector_first", "optimum")
    }
    for label in ("smol_init", "smol_standard", "step_entropy"):
        comparisons["guard_" + label] = rates["guard"][roster[label]]
    for name, base in comparisons.items():
        delta = rates["guard"][idx] - base
        low, high = np.quantile(delta[order].mean(1), [0.025, 0.975])
        yield dict(
            regime=mode,
            reference=name,
            delta=f"{delta.mean():.12g}",
            lower=f"{low:.12g}",
            upper=f"{high:.12g}",
            positive=int((delta > 0).sum()),
            by_seed=" ".join(map(str, delta.tolist())),
        )


def run(folder):
    with gzip.open(folder / "reference.jsonl.gz", "rt") as f:
        refs = {
            (r["id"] + "/" + r["role"], r["budget"]): r
            for r in map(json.loads, f)
            if "sentinel" in r
        }
    source = list(cases(folder))
    scores, paths, report, differences = {}, [], [], []
    labels = None
    for d in PEER:
        tasks = [(r, s) for r in source if r["design"] == d for s in ROLES[r["regime"]]]
        for h in (3, 4):
            data = read_archive(folder / f"{d}-{h}.npz")
            roster = groups(data["names"].tolist())
            if labels is None:
                labels = data["names"].tolist()
            require(labels == data["names"].tolist(), "controller order changed")
            records, rates = grade(data, tasks, refs)
            paths.extend(records)
            for mode, row in rates.items():
                scores[d, mode, h] = row
        print(d, len(paths), "guarded menu-budget cases so far", flush=True)
    require(
        len(paths) == len(refs) == 1018 and {(r["id"], r["budget"]) for r in paths} == refs.keys(),
        "wrong guarded cases",
    )
    pack(folder / "guard.jsonl.gz", paths)
    for d in (*PEER, "all"):
        for mode in COUNTS:
            for h in (3, 4, "avg"):
                key = d, mode, h
                if d == "all":
                    scores[key] = average([scores[design, mode, h] for design in PEER])
                elif h == "avg":
                    scores[key] = average([scores[d, mode, b] for b in (3, 4)])
                if d == "all" and h == "avg":
                    differences.extend(contrast(mode, scores[key], roster))
                for label, idx in roster.items():
                    values = {k: f"{v[idx].mean():.12g}" for k, v in scores[key].items()}
                    report.append(dict(design=d, regime=mode, budget=h, policy=label, **values))
    save_rows(folder / "guard.csv", report)
    save_rows(folder / "guard_contrasts.csv", differences)
