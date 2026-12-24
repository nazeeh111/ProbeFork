"""Compare the public diagnostics to full sets of attainable outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from itertools import combinations_with_replacement

from probefork import Table, check_coverage, coverage, coverage_proof
from probefork.realize import construction, realize

from .decision import COLUMNS, PRESCRIBED
from .lift import lift
from .verify import CASES, Independent, check


def compare(algo, budget, history=()):
    """Reconstruct every stated row loss and independently price the witness."""
    table = Table(algo.n, algo.cols)
    state = algo.full
    for j, bit in history:
        state &= algo.cols[j] if bit else ~algo.cols[j]
    h = budget - len(history)
    ref = algo.report(h, state)
    proved = coverage_proof(table, budget, history)
    public = coverage(table, budget, history)
    check(proved["result"] == public, "producer inconsistency")
    check(check_coverage(table, budget, proved, history), "valid coverage rejected")
    check(public["remaining"] == h and public["optimum"] == ref["optimum"], "optimum")
    for item, expected in zip(public["rows"], ref["rows"], strict=True):
        fields = dict(item)
        path = fields.pop("witness")
        check(
            json.dumps(fields, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "incorrect constrained loss",
        )
        if path is None:
            check(fields["solve_loss"] is None, "missing witness")
            continue
        check(type(path) is list and len(path) <= h, "bad witness length")
        remaining, live, value = h, state, 0
        for j in path:
            check(type(j) is int and 0 <= j < len(algo.cols), "invalid test")
            col = algo.cols[j]
            child = live & (col if col & (1 << fields["row"]) else ~col)
            check(child and child != live, "uninformative witness")
            remaining -= 1
            value += algo.best(live ^ child, remaining)
            live = child
        check(live in algo.classes, "uncertified witness leaf")
        check(value + live.bit_count() + fields["solve_loss"] == ref["optimum"], "wrong price")
    return len(public["rows"])


def corrupt(table, budget):
    proof = coverage_proof(table, budget)
    count = 0

    def reject(keys, bad):
        nonlocal count
        p = deepcopy(proof)
        node = p
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = bad
        check(not check_coverage(table, budget, p), f"accepted tampering at {keys}")
        count += 1

    reject(("problem", "budget"), budget + 1)
    reject(("problem", "history"), [[0, 0]])
    reject(("optimality", "nodes", f"{table.full}/{budget}", 0), float(proof["result"]["optimum"]))
    reject(("optimality", "target"), [])
    reject(("result", "remaining"), True)
    reject(("result", "optimum"), proof["result"]["optimum"] + 1)
    reject(("result", "rows"), proof["result"]["rows"][:-1])
    for i, record in enumerate(proof["result"]["rows"]):
        base = ("result", "rows", i)
        for field in ("miss_loss", "solve_loss", "minimum_tests", "row"):
            reject((*base, field), -1)
        reject((*base, "status"), "unknown")
        reject((*base, "witness"), [False])
        reject((*base, "witness"), [] if record["witness"] else [table.m])
        if record["witness"]:
            reject((*base, "witness"), record["witness"][:-1])
    check(not check_coverage(table, budget + 1, proof), "accepted stale horizon")
    other = Table(table.n, (*table.columns[:-1], table.columns[-1] ^ 1))
    check(not check_coverage(other, budget, proof), "accepted stale table")
    return count + 2


def physical(combined, verilog):
    from tools import optical_replay, verilog_replay

    originals = list(combined.rows())
    verified = 0
    for device in ("circuit", "aperture", "grating"):
        system = realize(combined, device)
        if device == "circuit" and not verilog:
            continue
        if device == "circuit":
            matrices = verilog_replay.replay_family(system.as_dict())
        else:
            matrices = {
                k: optical_replay.replay(getattr(system, k).as_dict())
                for k in ("base", "left", "right", "control")
            }
        for i, key in enumerate(("base", "left", "right", "control")):
            expected = [list(r[:-3]) + ([] if i == 0 else [r[i - 4]]) for r in originals]
            check(matrices[key] == expected, f"{device} simulator mismatch")
            verified += sum(len(x) for x in expected)
    return verified


def audit(verilog=False, exhaustive=True):
    totals = Counter()
    for name, (n, budget, cols) in CASES.items():
        pair = Table(n, cols)
        if name.startswith("same-rows"):
            check(construction(name) == pair, "seed changed")
            for d in (1, 2):
                actual = construction(name, order=2 + d)
                check(actual == Table(n << d, lift(n, cols, d, 3)), "parity lift changed")
                totals["lifted_tables"] += 1
        totals["physical_bits"] += physical(pair, verilog)
        for c in cols[-3:-1]:
            table = Independent(n, (*cols[:-3], c))
            totals["seed_rows"] += compare(table, budget)
            totals["rejected"] += corrupt(Table(n, table.cols), budget)
    for label, n, cols in (("prescribed", 18, PRESCRIBED), ("opening", 26, COLUMNS)):
        totals[f"{label}_device_bits"] = physical(Table(n, cols), verilog)
        totals[f"{label}_rows"] = sum(
            compare(Independent(n, (*cols[:-3], c)), 3) for c in cols[-3:-1]
        )
    if exhaustive:
        # Complementing a test and permuting test indices preserve the prices.
        # Include nonsplitting columns, aliases, dead branches and partial histories.
        for columns in combinations_with_replacement(range(8), 3):
            totals["small_tables"] += 1
            algo = Independent(4, columns)
            for budget in range(4):
                totals["small_rows"] += compare(algo, budget)
            for j, c in enumerate(columns):
                for bit in (0, 1):
                    if c or not bit:
                        totals["history_rows"] += compare(algo, 3, ((j, bit),))
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verilog", action="store_true")
    parser.add_argument("--seeds-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.verilog, not args.seeds_only), indent=2))
