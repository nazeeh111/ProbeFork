"""Reconstruct against inputs only. Keep compact per-array fingerprints for comparison."""

import sys
from collections import Counter

import numpy as np

from tools.unknownreplay.evidence import worlds
from tools.unknownreplay.grid import Grid, greedy, trees

from . import BASELINES, COHORTS, METHODS, PLAN, fingerprint, require
from .analysis import Bootstrap, seed_rows, statistics
from .checks import invariance, literal_prices, precision, signs_on_cells
from .inputs import cohort, inventory, pools
from .orders import priority_stream, sensitivity
from .policy import bounds, hand, solve
from .rules import classical


def fingerprints(groups):
    return {
        category: {tag: fingerprint(x) for tag, x in arrays.items()}
        for category, arrays in groups.items()
    }


def reconstruct(tag, bank, rng, labels, exclusions, cert):
    names, inputs, forced = cohort(tag, exclusions)
    grid = Grid(inputs)
    priority = np.array([next(rng) for _ in names], np.int8)
    order = priority[np.arange(len(inputs)) // 2]
    plain, ref, cost = classical(grid, order, forced)
    margins = {}
    mask, fine = solve(grid, bank, margins=margins)
    counts = invariance(grid, bank, mask)
    lo, hi = bounds(grid, mask)
    literal_prices(grid.words[0].tolist(), mask[:, 0], lo[:, 0], hi[:, 0])
    learned = trees(greedy(mask, order))
    actions = np.vstack((plain, hand(grid, order, margins), learned))
    trace, used, changed = worlds(grid, actions)
    totals, floor = statistics(trace, used, changed, forced, cost, actions[:, :, 0], lo, hi)
    groups, rows, means, cost_after = seed_rows(tag, labels, totals, floor)
    actual = trace["specimen"][len(BASELINES) :]
    require(np.all(hi <= ref["specimen"]), "exceeded exact planner", tag)
    require(np.array_equal(groups["shared"][0], forced.sum(1).max(1)), "shared tie handling")
    require(np.array_equal(groups["specimen"][0], forced.max(2).sum(1)), "public planner")
    require(
        np.all((trace["spent"][len(BASELINES) :] == 3) | trace["joint"][len(BASELINES) :]), "early exit"
    )
    for name, metric in (("expert", "assisted"), ("specimen", "specimen"), ("joint", "joint")):
        i = labels.index(name)
        require(np.array_equal(trace[metric][i].sum(1), ref[metric]), "exact count", name)
        require(np.array_equal(trace["spent"][i].sum(1), ref[metric + "_cost"]), "exact price", name)
    precision_check = precision(grid, mask, fine, order, learned, actual, lo, hi)
    deployments = dict(
        ids=names,
        columns=inputs,
        forced=forced,
        priority=order,
        roster=np.array(labels),
        maximizers=mask,
        actions=actions,
        low=lo,
        high=hi,
        **trace,
    )
    counts.update(
        systems=len(names),
        trees=int(actions.size // 7),
        paths=int(trace["specimen"].size),
        maximizing_sets=int(mask.size),
        reference_values=sum(x.size for x in ref.values()),
        forced_counts=int(forced.size),
        purchases=int(trace["spent"].sum()),
    )
    counts["exact_scalar_scores"] = int(grid.legal.sum()) * len(margins)
    margin = min(t[0] for t in margins.values())
    exact = unrounded(grid, margins, labels, totals, actions)
    facts = dict(
        counts=counts,
        signs=signs_on_cells(grid, cert),
        margin_ticks=margin,
        unrounded=exact,
        precision=precision_check,
        optimal_suffix_purchases=cost_after,
    )
    archive = fingerprints(dict(deployment=deployments, reference=ref))
    variations = {}
    if tag in ("aperture", "pilot"):
        facts["order_sensitivity"], variations = sensitivity(grid, mask, groups, lo, hi)
    return archive, groups, rows, means, facts, variations


def unrounded(grid, enclosures, labels, totals, actions):
    """Outer intervals over all exact-real maximizing scalar policies."""
    names = list(enclosures)
    indices = np.array([labels.index(name) for name in names])
    possible = np.stack([enclosures[name][1] for name in names])
    lo, hi = bounds(grid, possible)
    starts = actions[indices, :, 0]
    impossible = (possible[:, :, 0] & (1 << starts)) == 0
    require(np.all((possible != 0) == grid.legal.any(axis=-1)), "missing exact choice")
    paired_lo = 2 * lo.reshape(len(indices), -1, 2).sum(2)
    paired_hi = 2 * hi.reshape(len(indices), -1, 2).sum(2)
    learned = indices != labels.index("hand")
    require(
        np.all(
            (totals["low"][indices[learned]] <= paired_lo[learned])
            & (paired_hi[learned] <= totals["high"][indices[learned]])
        ),
        "bin inclusion",
    )
    out = {}
    for mode in dict.fromkeys(name.split("-")[0] for name in names):
        take = np.array([name.split("-")[0] == mode for name in names])
        observed = totals["specimen"][indices[take]].sum() // 2
        out[mode] = [
            int(observed),
            int(lo[take].sum()),
            int(hi[take].sum()),
            int((hi[take] != lo[take]).sum()),
            int(impossible[take].sum()),
        ]
    return out


def replay(folder, pilot):
    bank, reports, training, signs = inventory(folder, pilot)
    exclusions = None if pilot else pools()
    labels = list(BASELINES) + list(bank)
    require(len(labels) == (32 if pilot else 400), "method count")
    order = priority_stream()
    inference = Bootstrap(pilot)
    tables = dict(certificates=signs, training=training, per_seed=[], summary=[], contrasts=[])
    archive, cohorts = {}, {}
    for key in ("pilot",) if pilot else COHORTS:
        print("Reconstructing", key, file=sys.stderr, flush=True)
        arrays, groups, rows, means, stats, changes = reconstruct(
            key, bank, order, labels, exclusions, signs
        )
        intervals, stats["resamples"], endpoints = inference.contrasts(key, groups, changes)
        if endpoints:
            stats["order_sensitivity"]["endpoint_bounds"] = endpoints
        tables["per_seed"].extend(rows)
        tables["summary"].extend(means)
        tables["contrasts"].extend(intervals)
        archive[key], cohorts[key] = arrays, stats
    return dict(
        protocol=PLAN,
        pilot=pilot,
        reports=reports,
        labels=labels,
        tables=tables,
        archive=archive,
        cohorts=cohorts,
    )


def receipt(record):
    totals = Counter()
    reference = {}
    summaries = {}
    fields = (
        "tied",
        "affected_cells",
        "affected_trees",
        "affected_openings",
        "gained",
        "lost",
        "sensitive",
        "spread",
    )
    for key, item in record["cohorts"].items():
        totals.update(item["counts"])
        reference[key] = {k: v for k, v in item.items() if k != "precision"}
        summaries[key] = {m: [item["precision"][m][k] for k in fields] for m in METHODS}
    tables = record["tables"]
    certificates = {}
    for r in tables["certificates"]:
        certificates.setdefault(r["policy"], []).append(r["settings"])
    return dict(
        protocol=PLAN,
        counts=dict(totals),
        tables={k: len(v) for k, v in tables.items()},
        primary=[v for v in tables["contrasts"] if v["primary"]],
        largest_settings=certificates,
        cohorts=reference,
        precision=summaries,
        precision_fields=fields,
    )
