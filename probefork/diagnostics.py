"""Why a particular diagnosis can be missed, with checkable witnesses.

For each row, price the constraints "solve this row" and "leave this row
unresolved" in units of total certificates lost on the current survivor set.
An unrestricted tree may stop at any time. At a leaf the exact reader is
mandatory. Resolving an entire non-singleton signature class is a success.

The producer runs shortest paths on the optimality DAG. The independent
checker uses a backward recursion with two constrained values per live row.
"""

from __future__ import annotations

import json

from .certificates import check_optimum
from .core import History, Table, indices
from .encoding import encode, node
from .oracle import Oracle

STATUS = ("impossible", "costly", "optional", "mandatory")


def _problem(table: Table, budget: int, history: History):
    if type(budget) is not int or type(history) not in (list, tuple) or budget < len(history):
        raise ValueError("invalid budget or history")
    if any(type(entry) not in (list, tuple) or len(entry) != 2 for entry in history):
        raise ValueError("expected test and reading pairs")
    rows = indices(table.survivors(history))
    if len(rows) == table.n:
        child = table
    else:
        cols = tuple(sum(((c >> i) & 1) << j for j, i in enumerate(rows)) for c in table.columns)
        child = Table(len(rows), cols)
    return child, rows, budget - len(history)


def _state(table: Table, budget: int, history: History):
    return dict(
        n=table.n,
        columns=[encode(x) for x in table.columns],
        budget=encode(budget),
        history=[list(x) for x in history],
    )


def _label(cost, skip):
    if cost is None:
        return "impossible"
    if cost:
        return "costly"
    return "optional" if skip == 0 else "mandatory"


def _analyze(table, budget, history, *, proof):
    t, rows, horizon = _problem(table, budget, history)
    planner = Oracle(t)
    score = planner.value(horizon).solved
    n = t.n
    infinity = n + 1
    force = [(infinity, ()) for _ in rows]
    miss = [infinity] * n
    first = [None] * n
    # Every route to a given (live, remaining) has the same available
    # informative actions. Only the smallest accumulated loss can help.
    level = {t.full: (0, ())}
    h = horizon
    while level:
        nxt = {}
        for mask, (loss, path) in level.items():
            if planner.certified(mask):
                for i in indices(mask):
                    force[i] = min(force[i], (loss, path))
                    if first[i] is None:
                        first[i] = horizon - h
                continue
            best = planner.value(h, mask).solved
            # Stopping here gives an honest unresolved report for every live row.
            for i in indices(mask):
                miss[i] = min(miss[i], loss + best)
            if not h:
                continue
            for j in t.splitters(mask):
                high = t.columns[j] & mask
                low = high ^ mask
                made = planner.value(h - 1, high).solved + planner.value(h - 1, low).solved
                edge = best - made
                candidate = (loss + edge, path + (j,))
                for dest in (high, low):
                    if dest not in nxt or candidate < nxt[dest]:
                        nxt[dest] = candidate
        level = nxt
        h -= 1

    summary = []
    for i, original in enumerate(rows):
        price, path = force[i]
        cost = None if price == infinity else price
        skip = None if miss[i] == infinity else miss[i]
        summary.append(
            dict(
                row=original,
                status=_label(cost, skip),
                minimum_tests=first[i],
                solve_loss=cost,
                miss_loss=skip,
                witness=None if cost is None else list(path),
            )
        )
    result = dict(remaining=horizon, optimum=score, rows=summary)
    if proof:
        return dict(
            problem=_state(table, budget, history), optimality=planner.proof(horizon), result=result
        )
    return result


def coverage(table: Table, budget: int, history: History = ()) -> dict:
    """Classify every live row across *all* count-optimal trees, ignoring cost ties.

    The total budget includes the supplied transcript. A witness is a list
    of test indices along one hypothetical row. Follow the path while it is
    consistent with observations. If an answer differs, switch to an optimal
    continuation. The path attains solve_loss. It need not be shortest.
    """
    return _analyze(table, budget, history, proof=False)


def coverage_proof(table: Table, budget: int, history: History = ()) -> dict:
    """Return the row report and a Bellman certificate for independent checking."""
    return _analyze(table, budget, history, proof=True)


def _same(a, b):
    # Keep booleans and floats distinct from integer counts.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def _verify(table, budget, history, proof):
    t, rows, horizon = _problem(table, budget, history)
    if set(proof) != {"problem", "optimality", "result"}:
        return False
    if not _same(proof["problem"], _state(table, budget, history)):
        return False
    if not check_optimum(t, horizon, proof["optimality"]):
        return False
    nodes = proof["optimality"]["nodes"]
    result = proof["result"]

    def val(mask, h):
        return nodes[node(mask, h)][0]

    top = val(t.full, horizon)
    if (
        set(result) != {"remaining", "optimum", "rows"}
        or type(result["rows"]) is not list
        or not _same([result["remaining"], result["optimum"]], [horizon, top])
        or len(result["rows"]) != t.n
    ):
        return False
    # Value with an enforced resolution, value with an enforced miss,
    # and the minimum number of tests among routes that can resolve this row.
    dynamic = {}
    ordered = sorted((int(k.split("/")[1], 0), int(k.split("/")[0], 0)) for k in nodes)
    for h, mask in ordered:
        live = indices(mask)
        legal = [c for c in t.columns if 0 < (mask & c) < mask]
        if not legal:
            dynamic[mask, h] = {i: (len(live), -1, 0) for i in live}
            continue
        entries = {}
        for i in live:
            win, lose, depth = -1, 0, horizon + 1
            if h:
                for c in legal:
                    branch = mask & (c if c >> i & 1 else ~c)
                    good, bad, d = dynamic[branch, h - 1][i]
                    other = val(mask ^ branch, h - 1)
                    if good >= 0:
                        win = max(win, good + other)
                        depth = min(depth, 1 + d)
                    if bad >= 0:
                        lose = max(lose, bad + other)
            entries[i] = win, lose, depth
        dynamic[mask, h] = entries

    for i, rec in enumerate(result["rows"]):
        win, lose, d = dynamic[t.full, horizon][i]
        cost = top - win if win >= 0 else None
        skip = top - lose if lose >= 0 else None
        witness = rec["witness"]
        if win < 0:
            if witness is not None:
                return False
        else:
            if type(witness) is not list or len(witness) > horizon:
                return False
            h, mask, earned = horizon, t.full, 0
            for j in witness:
                if type(j) is not int or j not in t.splitters(mask):
                    return False
                c = t.columns[j]
                child = mask & (c if c >> i & 1 else ~c)
                h -= 1
                earned += val(mask ^ child, h)
                mask = child
            if t.splitters(mask) or earned + mask.bit_count() != win:
                return False
        expected = dict(
            row=rows[i],
            status=_label(cost, skip),
            minimum_tests=d if win >= 0 else None,
            solve_loss=cost,
            miss_loss=skip,
            witness=witness,
        )
        if not _same(rec, expected):
            return False
    return True


def check_coverage(table: Table, budget: int, proof: dict, history: History = ()) -> bool:
    """Verify both bounds and row witnesses against an externally fixed problem."""
    if type(proof) is not dict:
        return False
    try:
        return _verify(table, budget, history, proof)
    except (TypeError, ValueError, IndexError, KeyError, RecursionError, AttributeError):
        return False
