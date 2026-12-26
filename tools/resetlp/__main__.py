"""Check both sides of the finite reset ratio without importing an optimizer."""

import json
from fractions import Fraction
from math import prod
from pathlib import Path


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


def all_batches(depth):
    """Count actual prefixes in leftmost packs, then combine affordable packs."""
    batches = {(): 0}
    for d in range(1, depth + 1):
        earlier = list(batches.items())
        prefixes = set()
        for path in range(1 << (d - 1)):
            # Heap labels for the terminal parent and all its ancestors.
            parent = (1 << (d - 1)) + path
            while parent:
                prefixes.add(parent)
                parent //= 2
            if len(prefixes) > depth:
                break
            for batch, used in earlier:
                cost = used + len(prefixes)
                if cost <= depth:
                    batches[(*batch, (d, path + 1))] = cost
    del batches[()]
    return batches


def coverage(batch, cost, b):
    """Count switched strings and uncovered tuples of active paths."""
    total = 1 << (b - cost)
    row = []
    for i in range(1, b - 1):
        active = [(1 << (d - 1), r) for d, r in batch if d >= i]
        choices = prod(n for n, _ in active)
        missed = prod(n - r for n, r in active)
        row.append(Fraction((total - 2) * (choices - missed), total * choices))
    return row


def verify(record):
    b = record["budget"]
    require(type(b) is int and b >= 3, "invalid budget")
    y = tuple(map(Fraction, record["increments"]))
    require(len(y) == b - 2 and min(y) >= 0, "invalid increments", b)
    # First disagreement at read b-d has probability 2^(1+d-b) on a mixed name.
    objective = [
        sum(Fraction(1, 1 << (b - d - 1)) for d in range(i, b - 1)) for i in range(1, b - 1)
    ]
    prime = sum(v * c for v, c in zip(y, objective, strict=True))
    require(prime == Fraction(record["ratio"]), "primal value", b)
    batches = all_batches(b - 2)
    for plan, cost in batches.items():
        coeff = coverage(plan, cost, b)
        use = sum(v * a for v, a in zip(y, coeff, strict=True))
        require(use <= 1, "infeasible primal", b, plan, use)

    bound = Fraction(0)
    payments = [Fraction(0)] * len(y)
    for weight, pairs in record["dual"]:
        w = Fraction(weight)
        plan = tuple(map(tuple, pairs))
        require(w >= 0 and plan in batches, "invalid dual plan", b, plan)
        bound += w
        for i, a in enumerate(coverage(plan, batches[plan], b)):
            payments[i] += w * a
    require(all(p >= c for p, c in zip(payments, objective, strict=True)), "dual gap", b)
    require(bound == prime, "objectives disagree", b, prime, bound)
    return len(batches), bound


def saved():
    records = json.loads(Path(__file__).with_name("certificates.json").read_text())
    require([r["budget"] for r in records] == list(range(3, 13)), "budget coverage")
    return records


if __name__ == "__main__":
    print("budget  plans  ratio  ratio / 2^(budget-3)")
    for record in saved():
        count, ratio = verify(record)
        b = record["budget"]
        print(b, count, ratio, ratio / (1 << (b - 3)))
