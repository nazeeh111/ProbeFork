"""Regrade every action, including the tree induced by an omitted implementation."""

from __future__ import annotations

from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from io import StringIO
import json

import numpy as np

from .devices import DESIGNS, PEER, require
from .systems import COUNTS, ROLES, cases, save, write

SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
PAIRS = (
    ("smol", "smol_init"),
    ("smol", "smol_standard"),
    ("smol", "step_entropy"),
    ("smol", "oracle"),
    ("smol", "entropy"),
    ("smol", "grid"),
    ("smol", "smol_summary"),
    ("smol", "smol_ordinary"),
    ("step_smol", "step_entropy"),
    ("step_smol", "smol"),
    ("step_hybrid", "step_classical"),
    ("step_smol", "step_smol_standard"),
)
FULL = (1 << 16) - 1


def save_rows(path, records):
    sink = StringIO()
    w = csv.DictWriter(sink, fieldnames=records[0], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    write(path, sink.getvalue().encode("ascii"))


def read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        require(len(set(archive.files)) == len(archive.files), "duplicate array")
        return {k: archive[k] for k in archive.files}


def groups(names):
    models = {"smol", "smol_init", "smol_standard", "smol_summary", "smol_ordinary", "grid"}
    refs = {"entropy", "classes", "ec2", "last"}
    learned = models | {"step_" + name for name in models} | {"step_hybrid"}
    plain = refs | {"step_" + name for name in refs} | {"step_classical", "fixed", "oracle"}
    result = defaultdict(dict)
    for i, key in enumerate(names):
        label, _, seed = key.partition(":")
        require(
            label in learned | plain and seed not in result[label],
            "unknown or duplicate controller",
        )
        result[label][seed] = i
    require(set(result) == learned | plain, "incomplete roster")
    idx = {}
    for label, mapping in sorted(result.items()):
        keys = list(map(str, SEEDS)) if label in learned else [""]
        require(set(mapping) == set(keys), "wrong training seed")
        idx[label] = [mapping[k] for k in keys]
    return idx


def words(cols):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(16))


def cells(cols):
    signatures = words(cols)
    return [sum(1 << i for i, y in enumerate(signatures) if x == y) for x in signatures]


def first(live):
    """Lookup index for the first one in a nonempty 16-bit set."""
    return np.log2(live & -live).astype(np.int32)


def replay(columns, paths, peer):
    """Follow each possible nominal truth and an optional external response."""
    k, p, n, b = paths.shape
    require(n == 16 and columns.shape == (p, 7), "wrong problem dimensions")
    require(paths.dtype.kind == "i" and paths.min() >= -1 and paths.max() < 7, "illegal test index")
    live = np.full((k, p, n), FULL, np.int32)
    outside = np.full((k, p), FULL, np.int32)
    holdings = np.zeros_like(outside)
    stopped = np.zeros_like(live, bool)
    rows = np.arange(k)[:, None]
    panels = np.arange(p)[None, :]
    truths = np.arange(16)[None, None, :]
    columns = columns.astype(np.int32)
    for choices in paths.transpose(3, 0, 1, 2):
        require(
            np.array_equal(choices, np.take_along_axis(choices, first(live), axis=2)),
            "action depends on unavailable information",
        )
        valid = choices >= 0
        require(not np.any(stopped & valid), "resumed after stopping")
        stopped |= ~valid
        c = columns[panels[:, :, None], choices]
        same = np.where(c >> truths & 1, c, FULL ^ c)
        next_live = np.where(valid, live & same, live)
        require(not np.any(valid & (next_live == live)), "constant or repeated test")
        live = next_live
        if peer is not None:
            admitted = choices[rows, panels, first(outside)]
            holdings += admitted >= 0
            selected = columns[panels, admitted]
            observed = peer[panels, admitted]
            possible = np.where(observed, selected, FULL ^ selected)
            outside = np.where(admitted >= 0, outside & possible, outside)
            require(not np.any(outside == 0), "empty after a splitting action")
    if peer is not None:
        require(
            np.array_equal(live[rows, panels, first(outside)], outside),
            "external path inconsistent with observations",
        )
    return live, outside, holdings


def grade(data, items, reference, b):
    columns = np.array([row["columns"][role] for row, role in items], np.uint32)
    ids = np.array([row["id"] + "/" + role for row, role in items])
    target = np.array([cells(tuple(map(int, c))) for c in columns], np.int32)
    require(
        np.array_equal(ids, data["ids"])
        and np.array_equal(columns, data["columns"])
        and np.array_equal(target, data["cell"]),
        "wrong problem or equivalence labels",
    )
    for key in ("q", "cost", "fixed", "subset"):
        require(
            np.array_equal([reference[i, b][key] for i in ids], data[key]),
            f"independent {key} mismatch",
        )
    traces = data["traces"]
    names = data["names"].tolist()
    roster = groups(names)
    require(traces.shape == (len(names), len(items), 16, b), "missing trajectory")
    healthy = np.array([row["groups"].index(0) for row, _ in items])
    p = np.arange(len(healthy))
    peer = None
    if "peer" in items[0][0]:
        peer = np.array([r["peer"][arm] for r, arm in items], np.int8)
    live, outside, steps = replay(columns, traces, peer)
    require(np.array_equal(live, data["live"]), "archived survivors differ from replay")
    won = live == target
    unique = np.bitwise_count(target) == 1
    costs = (traces >= 0).sum(-1)
    q = data["q"]
    best = q[None, :, 0]
    root = traces[:, :, 0, 0].astype(int)
    forced = np.where(root < 0, 0, q[p, root + 1])
    require((won.sum(2) <= forced).all() and (forced <= best).all(), "invalid opening value")
    opt = names.index("oracle")
    require(
        np.array_equal(won[opt].sum(1), q[:, 0])
        and np.array_equal(costs[opt].sum(1), data["cost"][:, 0]),
        "infeasible optimum",
    )
    require(np.array_equal(won[names.index("fixed")].sum(1), data["fixed"]), "wrong static score")
    for label, xx in roster.items():
        if "step_" + label in roster:
            yy = roster["step_" + label]
            require((won[yy].sum(2) >= won[xx].sum(2)).all(), "rollout failed to dominate base")
    values = dict(
        success=won.mean(2),
        singleton=(won & unique).mean(2),
        tie=(won & ~unique).mean(2),
        unresolved=1 - won.mean(2),
        tests=costs.mean(2),
        healthy=won[:, p, healthy].astype(float),
        healthy_alone=(won & unique)[:, p, healthy].astype(float),
        optimal_opening=(forced == best).astype(float),
        opening_regret=(best - forced) / 16,
        later_regret=(forced - won.sum(2)) / 16,
        survivor_count=np.bitwise_count(live).mean(2),
    )
    if peer is not None:
        healthy_present = ((outside >> healthy) & 1).astype(bool)
        certified = outside == target[p, first(outside)]
        blamed = certified & ~healthy_present
        values.update(
            peer_excluded=(~healthy_present).astype(float),
            false_fault=blamed.astype(float),
            false_singleton=(blamed & (np.bitwise_count(outside) == 1)).astype(float),
            false_tie=(blamed & (np.bitwise_count(outside) > 1)).astype(float),
            peer_unresolved=(~certified).astype(float),
            peer_tests=steps.astype(float),
        )
    output = {}
    for regime in COUNTS:
        idx = [i for i, (row, _) in enumerate(items) if row["regime"] == regime]
        require(len(idx) == len(ROLES[regime]) * COUNTS[regime], "incomplete stratum")
        metrics = {k: v[:, idx].mean(1) for k, v in values.items()}
        if regime == "parity":
            a, c = idx[::2], idx[1::2]
            common = (q[a, 1:] + q[c, 1:]).max(1)
            optimum = q[a, 0] + q[c, 0]
            margin = (forced[:, a] + forced[:, c] - common[None, :]) / 32
            actual = (won[:, a].sum(2) + won[:, c].sum(2) - common[None, :]) / 32
            same = root[:, a] == root[:, c]
            require(
                not np.any(same & (margin > 0)) and not np.any(actual > margin),
                "shared opening bound violated",
            )
            metrics.update(
                switched=(~same).mean(1),
                margin=margin.mean(1),
                realized=actual.mean(1),
                disjoint=np.full(len(names), (optimum > common).mean()),
                both=((forced[:, a] == q[a, 0]) & (forced[:, c] == q[c, 0])).mean(1),
            )
        output[regime] = metrics
    return output


def append_metrics(output, design, regime, budget, values, roster):
    """Descriptive intervals resample only optimization seeds on a fixed benchmark."""
    header = dict(design=design, regime=regime, budget=budget)
    for label, idx in roster.items():
        for i in range(len(idx)):
            rates = {m: float(v[idx[i]]) for m, v in values.items()}
            output["seeds"].append(
                dict(**header, policy=label, seed=SEEDS[i] if len(idx) > 1 else "", **rates)
            )
        properties = {m: float(v[idx].mean()) for m, v in values.items()}
        output["policies"].append(dict(**header, policy=label, **properties))
    if budget == "avg":
        rng = np.random.default_rng(81281)
        order = rng.integers(12, size=(10_000, 12))
        for a, b in PAIRS:
            v = values["success"]
            delta = v[roster[a]] - v[roster[b]]
            lower, upper = np.quantile(delta[order].mean(1), [0.025, 0.975])
            output["contrasts"].append(
                dict(
                    **header,
                    a=a,
                    b=b,
                    diff=delta.mean(),
                    lo=lower,
                    hi=upper,
                    positive=int((delta > 0).sum()),
                    by_seed=" ".join(map(str, delta.tolist())),
                )
            )


def average(group):
    keys = tuple(k for k in group[0] if all(k in g for g in group))
    return {k: np.mean([g[k] for g in group], axis=0) for k in keys}


def frontier_values(rows):
    """Compute rates from the reference table on 17-row and 16-row targets."""
    total = len(rows)
    missing = [r for r in rows if r["minimum"] is None]
    capable = [r for r in rows if "sentinel" in r]

    def avg(items, expr):
        return float(np.mean([expr(r) for r in items])) if items else ""

    return dict(
        cases=total,
        indistinguishable=len(missing),
        refutable=sum(r["minimum"] is not None and r["minimum"] <= r["budget"] for r in rows),
        random=avg(rows, lambda r: r["refuting"] / r["batches"]),
        sentinel_available=len(capable),
        sentinel_refines=sum(r["minimum"] is None for r in capable),
        control_native=avg(capable, lambda r: r["control_free"] / 17),
        control_strict=avg(capable, lambda r: r["control"]["strict_opt"] / 17),
        sentinel_opt=avg(capable, lambda r: r["sentinel"]["strict_opt"] / 17),
        strict_gain=avg(
            capable, lambda r: (r["sentinel"]["strict_opt"] - r["control"]["strict_opt"]) / 17
        ),
        forced_first=avg(capable, lambda r: (r["forced"] + 1) / 17),
        strictly_better_delayed=sum(r["sentinel"]["z"] > r["forced"] for r in capable),
        nonzero_timing=avg(capable, lambda r: (r["sentinel"]["z"] - r["forced"]) / 16),
        free_detection=sum(r["sentinel"]["z"] == r["sentinel"]["x"] for r in capable),
        optimal_at_uniform=sum(
            Fraction(r["sentinel"]["critical_prior"]) <= Fraction(1, 17) for r in capable
        ),
        max_threshold=max(
            (float(Fraction(r["sentinel"]["critical_prior"])) for r in capable), default=""
        ),
        mean_threshold=avg(capable, lambda r: float(Fraction(r["sentinel"]["critical_prior"]))),
    )


def summarize(folder):
    with gzip.open(folder / "reference.jsonl.gz", "rt") as f:
        gold = list(map(json.loads, f))
    reference = {(row["id"] + "/" + row["role"], row["budget"]): row for row in gold}
    require(len(reference) == len(gold), "repeated decision reference")
    source = list(cases(folder))
    output = defaultdict(list)
    measure = {}
    rows_seen, steps, expected_keys = 0, 0, set()
    index = None
    for name in DESIGNS:
        selected = [
            (row, arm) for row in source if row["design"] == name for arm in ROLES[row["regime"]]
        ]
        for b in (3, 4):
            data = read_archive(folder / f"{name}-{b}.npz")
            current = groups(data["names"].tolist())
            if index is None:
                index = current
            require(index == current, "controller order mismatch")
            expected_keys.update((row["id"] + "/" + arm, b) for row, arm in selected)
            metrics = grade(data, selected, reference, b)
            for regime in COUNTS:
                measure[name, regime, b] = metrics[regime]
            rows_seen += data["live"].size
            steps += int((data["traces"] >= 0).sum())
        print("Checked", name, rows_seen, "trajectories so far", flush=True)
    require(expected_keys == reference.keys(), "wrong reference inventory")
    for name in (*DESIGNS, "all"):
        for regime in COUNTS:
            for b in (3, 4, "avg"):
                if name == "all":
                    fields = [measure[d, regime, b] for d in DESIGNS]
                    values = average(fields)
                    extra = [measure[d, regime, b] for d in DESIGNS if d in PEER]
                    values.update({k: v for k, v in average(extra).items() if k not in values})
                    measure[name, regime, b] = values
                elif b == "avg":
                    measure[name, regime, b] = average([measure[name, regime, h] for h in (3, 4)])
                append_metrics(output, name, regime, b, measure[name, regime, b], index)
                if name != DESIGNS[0]:
                    local = [
                        entry
                        for entry in gold
                        if "minimum" in entry
                        and (name == "all" or entry["id"].startswith(name + "-"))
                        and "-" + regime + "-" in entry["id"]
                        and (b == "avg" or entry["budget"] == b)
                    ]
                    for group, records in (
                        ("all", local),
                        ("split", [r for r in local if r["minimum"] is None]),
                        ("prior-distinct", [r for r in local if r["minimum"] is not None]),
                    ):
                        if records:
                            output["frontier"].append(
                                dict(
                                    design=name,
                                    regime=regime,
                                    budget=b,
                                    group=group,
                                    **frontier_values(records),
                                )
                            )
    for file, rows in output.items():
        keys = dict.fromkeys(k for row in rows for k in row)
        output_rows = [{k: row.get(k, "") for k in keys} for row in rows]
        output_path = folder / (file + ".csv")
        # Formatting has a stable, finite, cross-platform precision.
        for row in output_rows:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    require(np.isfinite(v), "nonfinite metric")
                    row[k] = f"{v:.12g}"
        save_rows(output_path, output_rows)
    save(
        folder / "totals.json",
        dict(systems=len(source), menu_budgets=len(gold), trajectories=rows_seen, purchases=steps),
    )
    print(len(source), "systems,", len(gold), "menu/budget pairs and", steps, "purchases")
