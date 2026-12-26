"""Count every labeled policy including counterfactual responses to unused arms."""

from __future__ import annotations

import argparse
from itertools import combinations
import json

from .compare import summarize
from .controls import all_outcomes, tabulate
from .inputs import HERE, compare, digest, require, rows, views
from .planner import geometry


def public(arms, tests):
    """Check direct separation from every different name on a fixed batch."""
    mask = sum(1 << j for j in tests)
    return sum(
        not any(
            k != i and (other ^ word) & mask == 0
            for table in arms
            for k, other in enumerate(table)
        )
        for t in arms
        for i, word in enumerate(t)
    )


def recount(arms):
    mixed = all_outcomes(arms)
    stats = tabulate(mixed)
    one = [tabulate(all_outcomes((arm,))) for arm in arms]
    stats["known"] = sum(r["specimen"] for r in one)
    stats["known_cost"] = sum(r["specimen_cost"] for r in one)
    stats["full_specimen"] = public(arms, range(7))
    stats["fixed"] = max(public(arms, batch) for batch in combinations(range(7), 3))
    # Retain a fingerprint of all outcome counts, including suboptimal trees.
    census = sorted((*p, count) for p, count in mixed.items())
    return stats, (mixed.total(), len(mixed), digest(census))


def assemble():
    prices, counts = {}, {}
    for name in ("aperture", "phase", "homometry", "rewire", "adder"):
        stats, audited = [], []
        for row in rows(name):
            arms = views(row)
            totals, trace = recount(arms)
            info = geometry(arms, row["family"]["slot"])
            require(info["specimen"] == totals["full_specimen"], "specimen ceiling")
            stats.append((row["id"], totals, info))
            audited.append((row["id"], trace))
        prices[name] = summarize(stats)
        counts[name] = dict(
            systems=len(stats),
            policies=sum(r[1][0] for r in audited),
            outcome_buckets=sum(r[1][1] for r in audited),
            digest=digest(audited),
        )
    compare(HERE / "reference.json", prices)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", help="emit fresh counts")
    args = parser.parse_args()
    counts = assemble()
    if args.print:
        print(json.dumps(counts, sort_keys=True, indent=2))
    else:
        compare(HERE / "recount.json", counts)
        total = sum(x["policies"] for x in counts.values())
        print(f"Confirmed each optimum and range from {total:,} two-setting trees.")
        print(f"Also enumerated {2 * total:,} single-setting trees for known scores.")


if __name__ == "__main__":
    main()
