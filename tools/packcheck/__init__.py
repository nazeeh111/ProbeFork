"""Independently verify exact reset-ratio certificates using a cost dynamic program."""

from fractions import Fraction
from itertools import accumulate
import json
from math import lcm
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(isinstance(value, str) and re.fullmatch(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?", value),
            "expected a nonnegative integer or fraction in a string")
    return Fraction(value)


def prices(limit):
    """Count distinct prefixes in leftmost path unions, including the terminal parent."""
    rows = {}
    for depth in range(1, limit+1):
        last = [-1]*depth
        count = 0
        row = [0]
        for address in range(1 << (depth-1)):
            prefix = address
            for size in range(depth-1, -1, -1):
                # Addresses are ordered. A repeated prefix and its ancestors are paid for.
                if last[size] == prefix:
                    break
                last[size] = prefix
                count += 1
                prefix >>= 1
            if count > limit:
                break
            row.append(count)
        rows[depth] = row
    return rows


def envelope(increments, costs):
    """Greatest pre-switch coverage at each exact cost, over all affordable packings."""
    limit = len(increments)
    scale = lcm(*(y.denominator for y in increments)) << limit
    best = [0]+[-1]*limit
    for depth, x in enumerate(accumulate(increments), 1):
        target = x.numerator*(scale//x.denominator)
        row = costs[depth]
        parents = 1 << (depth-1)
        # Descending costs allow taking at most one group of paths at this depth.
        for spent in range(limit-depth, -1, -1):
            prior = best[spent]
            if prior < 0:
                continue
            step, remainder = divmod(target-prior, parents)
            require(remainder == 0, "unexpected denominator in packing recursion")
            for count in range(1, len(row)):
                total = spent+row[count]
                if total > limit:
                    break
                candidate = prior+count*step
                if candidate > best[total]:
                    best[total] = candidate
    # Cost c is reachable with one path at depth c.
    require(min(best) >= 0, "missing costs")
    return tuple(Fraction(v, scale) for v in best)


def switched(readings):
    choices = 1 << readings
    return Fraction(choices-2, choices)


def dual_bound(dual, costs, objective):
    """Charge every nonzero row of the dual to its covered increment columns."""
    require(type(dual) is list and dual, "expected a nonempty dual")
    limit = len(costs)
    changes = [Fraction(0)]*limit
    bound = Fraction(0)
    seen = set()
    for entry in dual:
        require(type(entry) is list and len(entry) == 2, "invalid dual entry")
        weight = number(entry[0])
        pairs = entry[1]
        require(type(pairs) is list and pairs, "expected a nonempty packing")
        counts = {}
        cost = 0
        for pair in pairs:
            require(type(pair) is list and len(pair) == 2, "invalid depth and count pair")
            depth, count = pair
            require(type(depth) is int and depth in costs and depth not in counts,
                    "invalid or repeated depth")
            require(type(count) is int and 0 < count < len(costs[depth]), "invalid path count")
            counts[depth] = count
            cost += costs[depth][count]
        require(cost <= limit, "unaffordable dual packing")
        key = frozenset(counts.items())
        require(key not in seen, "repeated dual packing")
        seen.add(key)
        bound += weight
        uncovered = weight*switched(limit+2-cost)
        # Each newly covered part contributes equally to columns 1 through depth.
        for depth in sorted(counts, reverse=True):
            covered = uncovered*Fraction(counts[depth], 1 << (depth-1))
            changes[depth-1] += covered
            uncovered -= covered
    for payment, target in zip(accumulate(reversed(changes)), reversed(objective), strict=True):
        require(payment >= target, "dual column is underfunded")
    return bound


def verify(record):
    """Return the exact optimum only after proving feasibility and matching objectives."""
    require(type(record) is dict and set(record) == {"budget", "ratio", "increments", "dual"},
            "invalid certificate fields")
    budget = record["budget"]
    require(type(budget) is int and budget >= 3, "invalid budget")
    raw = record["increments"]
    require(type(raw) is list and len(raw) == budget-2, "wrong number of increments")
    y = tuple(map(number, raw))
    ratio = number(record["ratio"])
    objective = [switched(budget-i) for i in range(1, budget-1)]
    require(sum(a*v for a, v in zip(objective, y, strict=True)) == ratio,
            "wrong primal objective")
    costs = prices(budget-2)
    for cost, mass in enumerate(envelope(y, costs)):
        require(switched(budget-cost)*mass <= 1, f"infeasible primal at ordinary cost {cost}")
    require(dual_bound(record["dual"], costs, objective) == ratio, "wrong dual objective")
    return ratio


def _object(items):
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


def read(path):
    """Validate the complete JSON list and return a mapping from budgets to optima."""
    records = json.loads(path.read_bytes(), object_pairs_hook=_object)
    require(type(records) is list and records, "expected a nonempty certificate list")
    checked = {}
    for index, record in enumerate(records, 1):
        try:
            value = verify(record)
            require(record["budget"] not in checked, "duplicate budget")
            checked[record["budget"]] = value
        except ValueError as error:
            raise ValueError(f"record {index} failed with {error}") from error
    return checked
