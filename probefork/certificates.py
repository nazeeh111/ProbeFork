"""Small certificate verifier. It does not call the optimizing recursion."""

from __future__ import annotations

from .core import Table, indices
from .encoding import node, number


def check_optimum(
    table: Table,
    budget: int,
    proof: dict,
    target: tuple[int, ...] | None = None,
    *,
    weights: tuple[int, ...] | None = None,
) -> bool:
    """Check every action bound, the attained best pair and all dependencies.

    A proof cannot choose its own table, target, budget or prior. Counts
    use unit mass unless positive integer row weights are supplied.
    """
    if type(budget) is not int or budget < 0 or type(proof) is not dict:
        return False
    try:
        goals = list(table.blocks if target is None else target)
        if any(type(s) is not int or s <= 0 or s > table.full for s in goals):
            return False
        rows = [frozenset(indices(s)) for s in goals]
        if sum(map(len, rows)) != table.n or len(set().union(*rows)) != table.n:
            return False
        metadata = {"columns": list(table.columns), "target": goals}
        if weights is not None:
            weights = tuple(weights)
            if len(weights) != table.n or any(type(w) is not int or w < 1 for w in weights):
                return False
            metadata["weights"] = list(weights)
        if set(proof) != {"n", "budget", "nodes", *metadata}:
            return False
        if number(proof["n"]) != table.n or number(proof["budget"]) != budget:
            return False
        for key, expected in metadata.items():
            values = proof[key]
            if type(values) is not list or len(values) != len(expected):
                return False
            if [number(x) for x in values] != expected:
                return False
    except (ValueError, TypeError, OverflowError):
        return False
    nodes = proof["nodes"]
    if type(nodes) is not dict:
        return False
    # Work downward from the root. Check child values where they are used
    # and independently verify them at the next lower horizon.
    todo = {(frozenset(range(table.n)), budget)}
    seen = set()

    def lookup(s, b):
        name = node(sum(1 << i for i in s), b)
        pair = nodes.get(name)
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("missing or malformed node")
        success, cost = map(number, pair)
        if min(success, cost) < 0:
            raise ValueError("invalid node")
        return name, (success, -cost)

    try:
        while todo:
            state, b = todo.pop()
            key, value = lookup(state, b)
            if key in seen:
                continue
            seen.add(key)
            mass = len(state) if weights is None else sum(weights[i] for i in state)
            optimum = (0, 0)
            if any(state <= block for block in rows):
                optimum = (mass, 0)
            elif b:
                for j in range(table.m):
                    high = frozenset(i for i in state if table.read(i, j))
                    low = state - high
                    if not high or not low:
                        continue
                    todo.update(((low, b - 1), (high, b - 1)))
                    a = lookup(low, b - 1)[1]
                    z = lookup(high, b - 1)[1]
                    optimum = max(optimum, (a[0] + z[0], a[1] + z[1] - mass))
            if value != optimum:
                return False
    except ValueError:
        return False
    return seen == nodes.keys()
