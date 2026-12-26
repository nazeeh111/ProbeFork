"""Find the new tap and certify the gate count for this particular response column."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from . import require
from .circuits import GATE, ONES, identity
from .witness import TAPS, source


def responses(base, vector):
    """Columns are the responses of all original wires to the sixteen possible faults."""
    signals = [ONES*((vector >> i) & 1) for i in range(8)]
    low, high = [0]*44, [0]*44
    for row, fault in enumerate(base["hypotheses"]):
        (high if fault["stuck"] else low)[fault["site"]] |= 1 << row
    for site, (gate, a, b) in enumerate(base["apparatus"]["gates"], 8):
        actual = GATE[gate](signals[a], signals[b])
        signals.append((actual | high[site]) & ~low[site])
    return signals


def outputs(first, second):
    return {f(a, b) for a in first for b in second for f in GATE.values()}


def three_gates(wires):
    """All response masks requiring zero through three added two-input gates."""
    original = set(wires) | {0, ONES}
    first = outputs(original, original)
    next_gate = {p: outputs({p}, original | {p}) for p in first}
    second = set.union(*next_gate.values())
    serial = outputs(second, original)
    parallel = outputs(first, first)
    reuse = set.union(*(outputs({p}, y) for p, y in next_gate.items()))
    return original | first | second | serial | parallel | reuse


def serial_chain(wires, wanted):
    """Look for a four-gate readout with one new primary tap at each stage."""
    original = {value: wire for wire, value in enumerate(wires)}
    current = {value: (wire, []) for value, wire in original.items()}
    seen = set(original)
    for depth in range(4):
        new = {}
        for a, wire in original.items():
            for b, (tap, path) in current.items():
                for op, f in GATE.items():
                    z = f(a, b)
                    if z in seen:
                        continue
                    seen.add(z)
                    program = [*path, [op, wire, tap]]
                    if z in (wanted, wanted ^ ONES):
                        return program, int(z != wanted)
                    new[z] = (44+depth, program)
        current = new
    return None


def search():
    row = source()
    base = row["family"]["base"]
    wanted = row["columns"]["right"][0] ^ 312
    require(wanted == 54877, "selected response mask")
    witnesses = []
    counts = Counter()
    candidate = None
    census = []
    for v in range(256):
        wires = responses(base, v)
        census.append(wires)
        impossible = next(((i, j) for i, j in combinations(range(16), 2)
                           if ((wanted >> i) ^ (wanted >> j)) & 1
                           and not any(((w >> i) ^ (w >> j)) & 1 for w in wires)), None)
        if impossible is not None:
            witnesses.append({"vector": v, "equal_rows": list(impossible)})
            counts["indistinguishable_rows"] += 1
            continue
        choices = three_gates(wires)
        require(wanted not in choices and (wanted ^ ONES) not in choices, "cheaper readout", v)
        counts["enumerated"] += 1
        witnesses.append({"vector": v, "masks": len(choices), "digest": identity(sorted(choices))})
        if candidate is None:
            result = serial_chain(wires, wanted)
            if result is not None:
                chain, flip = result
                candidate = {"vector": v, "chain": chain, "invert": flip}
    require(candidate == {"vector": 35, "chain": [list(t) for t in TAPS], "invert": 1},
            "readout search", candidate)
    return {
        "target": wanted, "original_wire_responses_sha256": identity(census),
        "candidate": candidate, "screen": dict(counts), "proof": witnesses,
    }, census


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    result, _ = search()
    if not args.emit:
        reference = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(reference == result, "changed synthesis")
    print(json.dumps(result, indent=2, sort_keys=True))
