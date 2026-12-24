"""A post hoc decomposition of the joint cost of preserving an incumbent.

For each menu, solve a small hitting-set problem on the optimal success
sets. A blocking group is a subset of the incumbent contained in no
optimal success set. Its cardinality and the number of old successes at
risk are distinct quantities. No claim of preregistration or independence
between optimization seeds or between budget variants is intended.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .joint import bits
from .replay import N, REGIONS
from .scores import POLICIES, require


def blocker(required, optimal):
    """Minimum number of named cases that together preclude the best total.

    For each optimum O the group must intersect required minus O. Keep the
    first obstruction in increasing cardinality then increasing row order.
    No blockers exist when any optimum contains every required case.
    """
    missing = sorted({required & ~m for m in optimal}, key=int.bit_count)
    require(bool(missing), "no count-optimal set")
    if missing[0] == 0:
        return 0
    remaining = []
    for mask in missing:
        if not any(x & ~mask == 0 for x in remaining):
            remaining.append(mask)
    items = [1 << i for i in bits(required)]
    for n in range(1, len(items) + 1):
        for group in combinations(items, n):
            target = sum(group)
            if all(x & target for x in remaining):
                require(all(target & ~m for m in optimal), "invalid blocking set")
                require(
                    all(any((target ^ x) & ~m == 0 for m in optimal) for x in group),
                    "nonminimal blocking set",
                )
                return target
    raise AssertionError("the whole required set must already block")


def diagnose(menu_masks, solution, owner):
    optimal_count = int(solution["q"][owner, 0])
    optimal = [int(m) for m in menu_masks if int(m).bit_count() == optimal_count]
    prices = solution["solve_loss"][owner].tolist()
    best_by_mask = {}
    for i, policy in enumerate(POLICIES):
        original = int(solution["wins"][i, owner])
        if original not in best_by_mask:
            smallest = blocker(original, optimal)
            largest = max((prices[r] for r in bits(original)), default=0)
            lost = min((original & ~m).bit_count() for m in optimal)
            at_keep = menu_masks[(menu_masks & original) == original]
            require(len(at_keep) > 0, "infeasible incumbent")
            cost = optimal_count - int(np.bitwise_count(at_keep).max())
            require((cost == 0) == (lost == 0) == (smallest == 0), "inconsistent blocker")
            require(
                largest <= cost and (largest > 0) == (smallest.bit_count() == 1),
                "row-price inconsistency",
            )
            best_by_mask[original] = (smallest, largest, lost, cost)
        smallest, largest, lost, cost = best_by_mask[original]
        kept = int(solution["wins"][REGIONS["keep"].start + i, owner])
        full = int(solution["wins"][REGIONS["total"].start + i, owner])
        require(kept.bit_count() + cost == optimal_count, "different protected loss")
        require((original & ~full).bit_count() == lost, "different forced loss")
        yield policy, original, smallest, largest, lost, cost, optimal


class Conflicts:
    def __init__(self):
        self.buckets = defaultdict(Counter)
        self.cases = {}
        self.supports = 0
        self.largest = 0

    def add(self, cohort, budget, arm, system, cols, masks, solution, owner):
        self.supports += len(masks)
        self.largest = max(self.largest, len(masks))
        for policy, prior, smallest, price, lost, cost, best in diagnose(masks, solution, owner):
            kind = policy.partition(":")[0]
            size = smallest.bit_count()
            for h in (str(budget), "both"):
                counter = self.buckets[(cohort, h, kind)]
                counter["menus"] += 1
                counter["positive_cost"] += int(cost > 0)
                counter["forced_drops"] += lost
                counter["joint_cost"] += cost
                counter["largest_individual_cost"] += price
                counter["individual_bound_strict"] += int(cost > price)
                counter["all_individually_free"] += int(size >= 2)
                counter["cost_when_individually_free"] += int(size >= 2) * cost
                counter[f"minimum_size_{size}"] += 1
            if size < 2:
                continue
            example = {
                "cohort": cohort,
                "system": system,
                "budget": budget,
                "arm": arm,
                "policy": policy,
                "columns": list(cols),
                "incumbent": list(bits(prior)),
                "blocking_cases": list(bits(smallest)),
                "input_population": N,
                "joint_cost": cost,
                "forced_drops": lost,
                "attainable_sets": int(len(masks)),
                "optimal_sets": [list(bits(m)) for m in best],
            }
            if cohort in ("optics", "repoptics") and kind == "smol":
                self.cases.setdefault(f"{cohort}_smol_{size}", example)
            self.cases.setdefault(f"all_{size}", example)

    def record(self):
        return {
            "total_attainable_sets": self.supports,
            "largest_family": self.largest,
            "records": [
                dict(cohort=c, budget=b, policy=p, **dict(counts))
                for (c, b, p), counts in sorted(self.buckets.items())
            ],
            "examples": self.cases,
        }
