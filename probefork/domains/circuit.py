"""Combinational circuit diagnosis with single-site or single-pin faults."""

from __future__ import annotations

import random
from operator import and_, or_, xor

OPS = {"and": and_, "or": or_, "xor": xor}


def _design(rng: random.Random, adder: bool) -> dict:
    # Number primary wires first, then gate outputs in topological order.
    inputs = 10 if adder else 8
    gates = []

    def gate(op, x, y):
        gates.append([op, x, y])
        return inputs + len(gates) - 1

    if adder:
        # Five-bit ripple-carry adder feeding a parity checker.
        pins = rng.sample(range(inputs), inputs)
        checks = []
        carry = None
        for x, y in zip(pins[::2], pins[1::2]):
            prop = gate("xor", x, y)
            gen = gate("and", x, y)
            if carry is None:
                checks.append(prop)
                carry = gen
            else:
                checks.append(gate("xor", prop, carry))
                carry = gate("or", gen, gate("and", prop, carry))
        checks.append(carry)
    else:
        # Two-level cells with shared and reconverging signals.
        wires = list(range(inputs))
        for _ in range(7):
            wires.append(gate(rng.choice(["and", "or", "xor"]), *rng.sample(wires, 2)))
        checks = []
        for _ in range(10):
            x = gate(rng.choice(["and", "or", "xor"]), *rng.sample(wires, 2))
            checks.append(gate(rng.choice(["and", "or", "xor"]), x, rng.choice(wires)))
    while len(checks) > 1:
        a = checks.pop(rng.randrange(len(checks)))
        b = checks.pop(rng.randrange(len(checks)))
        checks.append(gate("xor", a, b))
    return {"inputs": inputs, "gates": gates, "out": checks[0]}


def _simulate(chip: dict, fault: dict, wires: list[int], ones: int) -> list[int]:
    """Execute one vector or a bit slice of many independent vectors."""
    state = wires.copy()
    site = fault["site"]
    for op, a, b in chip["gates"]:
        if len(state) == site:
            if "stuck" in fault:
                state.append(ones if fault["stuck"] else 0)
                continue
            if fault["pin"] == 0:
                a = fault["source"]
            else:
                b = fault["source"]
        state.append(OPS[op](state[a], state[b]))
    return state


def measure(apparatus: dict, hypothesis: dict, probe: dict) -> int:
    """Fresh evaluation independent of generation caches."""
    inputs = [(probe["vector"] >> i) & 1 for i in range(apparatus["inputs"])]
    return _simulate(apparatus, hypothesis, inputs, 1)[probe["wire"]]


def bank(rng: random.Random, n: int, mode: str = "train") -> dict | None:
    """Build a candidate library and two menus of possible measurements."""
    if mode not in {"train", "mechanism", "structure"} or not 8 <= n <= 24:
        raise ValueError("use 8–24 candidates and train, mechanism or structure")
    chip = _design(rng, mode == "structure")
    width = chip["inputs"]
    # Complete truth functions use one bit per input assignment.
    count = 1 << width
    ones = (1 << count) - 1
    inputs = [ones // ((1 << (1 << i)) + 1) << (1 << i) for i in range(width)]
    faults = []
    for site, (_, a, b) in enumerate(chip["gates"], width):
        if mode == "mechanism":
            for pin in (0, 1):
                for source in rng.sample([w for w in range(site) if w not in (a, b)], 4):
                    faults.append({"site": site, "pin": pin, "source": source})
        else:
            faults.extend({"site": site, "stuck": bit} for bit in (0, 1))
    rng.shuffle(faults)
    known = {_simulate(chip, {"site": -1}, inputs, ones)[-1]}
    rows, states = [], []
    for fault in faults:
        state = _simulate(chip, fault, inputs, ones)
        # The restriction concerns the complete external truth functions.
        result = state[-1]
        if result in known or not count // 16 <= result.bit_count() <= count * 15 // 16:
            continue
        rows.append(fault)
        states.append(state)
        known.add(result)
        if len(rows) == n:
            break
    if len(rows) != n:
        return None

    # One measurement fixes the primary inputs and samples one wire.
    # The base station monitors the output. A fixture can add one internal read.
    base, extra, bits = [], [], []
    full = (1 << n) - 1
    taps = list(range(width, chip["out"]))
    rng.shuffle(taps)
    taps = list(dict.fromkeys([chip["out"] - 1, chip["out"] - 2] + taps[:6]))
    for dest, wires, num in [(base, [chip["out"]], 96), (extra, taps, 32)]:
        seen = set()
        for wire in wires:
            functions = [s[wire] for s in states]
            for vector in rng.sample(range(count), num):
                col = sum(((v >> vector) & 1) << i for i, v in enumerate(functions))
                key = min(col, full ^ col)
                if not key or key in seen:
                    continue
                dest.append({"wire": wire, "vector": vector})
                bits.append(col)
                seen.add(key)
    return {
        "domain": "circuit",
        "apparatus": chip,
        "hypotheses": rows,
        "base": base,
        "extra": extra,
        "bits": bits,
    }


def describe(apparatus: dict, hypothesis: dict) -> str:
    site = hypothesis["site"]
    if "stuck" in hypothesis:
        return f"Wire {site} stuck at {hypothesis['stuck']}"
    return f"Gate {site} pin {hypothesis['pin']} wired to {hypothesis['source']}"


def describe_probe(apparatus: dict, probe: dict) -> str:
    name = "OUT" if probe["wire"] == apparatus["out"] else f"w{probe['wire']}"
    return f"{name} at {probe['vector']:0{apparatus['inputs']}b}"
