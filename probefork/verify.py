"""Small certificate verifier. It does not call the optimizing recursion."""
from __future__ import annotations

from .core import Table


def check_optimum(table: Table, budget: int, proof: dict,
                  target: tuple[int, ...] | None = None) -> bool:
    """Check each action bound, the attained best pair and all dependencies.

    A proof may not choose its own table, required resolution or budget.
    Counts are over the original rows. Queries are unit cost and the prior
    is uniform. The target is a partition encoded as disjoint bit sets.
    """
    if type(budget) is not int or budget < 0 or type(proof) is not dict:
        return False
    goals = list(table.blocks if target is None else target)
    if any(type(s) is not int or s<=0 or s>table.full for s in goals):
        return False
    rows = [frozenset(i for i in range(table.n) if (s>>i)&1) for s in goals]
    if sum(map(len,rows)) != table.n or len(set().union(*rows))!=table.n:
        return False
    if set(proof)!={"n","columns","budget","target","nodes"}:
        return False
    for key,val in [("n",table.n),("budget",budget)]:
        if type(proof[key]) is not int or proof[key]!=val:
            return False
    for key,val in [("columns",list(table.columns)),("target",goals)]:
        if type(proof[key]) is not list or proof[key]!=val or any(type(x) is not int for x in proof[key]):
            return False
    nodes=proof["nodes"]
    if type(nodes) is not dict:
        return False
    # Work downward from the root. Check child values where they are used
    # and independently verify them at the next lower horizon.
    todo={(frozenset(range(table.n)),budget)}
    seen=set()
    def lookup(s,b):
        name=f"{sum(1<<i for i in s)}/{b}"
        pair=nodes.get(name)
        if type(pair) is not list or len(pair)!=2 or any(type(v) is not int or v<0 for v in pair):
            raise ValueError("missing or malformed node")
        return name,(pair[0],-pair[1])
    try:
        while todo:
            state,b=todo.pop()
            key,value=lookup(state,b)
            if key in seen:
                continue
            seen.add(key)
            optimum=(0,0)
            if any(state<=block for block in rows):
                optimum=(len(state),0)
            elif b:
                for j in range(table.m):
                    high=frozenset(i for i in state if table.read(i,j))
                    low=state-high
                    if not high or not low:
                        continue
                    todo.update(((low,b-1),(high,b-1)))
                    a=lookup(low,b-1)[1]
                    z=lookup(high,b-1)[1]
                    optimum=max(optimum,(a[0]+z[0],a[1]+z[1]-len(state)))
            if value!=optimum:
                return False
    except ValueError:
        return False
    return seen==nodes.keys()
