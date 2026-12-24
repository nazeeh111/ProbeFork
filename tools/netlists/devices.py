"""Lower five pinned combinational circuits to ProbeFork gates.

Only the named signals from the original modules may fail. Inverters and
intermediate primitives introduced by lowering add no failure hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / "work" / "netlists"
RTL = HERE / "rtl"
DIGESTS = {
    "priority_encoder": "df28220d95b47df349a72803a9751aad331eb8e1435416e8686d00572a974dd5",
    "add8u_0FP": "f20308daab8d78bd52cb912514f2274d3338749ce6bea2bb890fbae3a2f8c573",
    "add8u_5HQ": "0cbd24c20cc3a143af2edb86802b1baf47bfc0b254282967fcfaebfce6bb9baf",
    "mul8u_1JFF": "ab83b286974365699b0d80af3890215e5769e6b0f514d9643d290732ce77815d",
    "mul8u_2AC": "2fe3f04a4f872e0b0dde913810fad8582eefa5cebe4e1ea7ff69be0483dd9d47",
}
DESIGNS = tuple(DIGESTS)
PEER = {DESIGNS[i]: DESIGNS[j] for (i, j) in ((1, 2), (2, 1), (3, 4), (4, 3))}
N = 1 << 16
ALL = (1 << N) - 1
INPUTS = tuple(ALL // ((1 << (1 << i)) + 1) << (1 << i) for i in range(16)) + (ALL,)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(name):
    digest = DIGESTS[name]
    text = (RTL / (name + ".v")).read_bytes()
    require(sha256(text).hexdigest() == digest, f"unexpected source for {name}")
    return text.decode("ascii")


@dataclass
class Network:
    name: str
    gates: list = field(default_factory=list)
    names: dict = field(default_factory=dict)
    outputs: list = field(default_factory=list)

    def __post_init__(self):
        # The seventeenth primary input is tied high. Site 17 stuck high
        # is a convenient portable representation of the healthy circuit.
        self.one = self.gate("and", 16, 16)

    def gate(self, op, a, b):
        k = len(self.gates) + 17
        require(op in ("and", "or", "xor") and 0 <= a < k and 0 <= b < k, "invalid primitive")
        self.gates.append([op, a, b])
        return k

    def invert(self, a):
        return self.gate("xor", a, self.one)

    def label(self, name, k):
        require(name not in self.names and k not in self.names.values(), "reused site")
        self.names[name] = k
        return k

    def apparatus(self):
        return dict(inputs=17, gates=self.gates, out=self.outputs[-1])

    def truth(self, site=None, stuck=1):
        """Bit j of each output is its value at 16-bit input j."""
        state = list(INPUTS)
        for op, a, b in self.gates:
            if len(state) == site:
                word = ALL if stuck else 0
            elif op == "and":
                word = state[a] & state[b]
            elif op == "or":
                word = state[a] | state[b]
            else:
                word = state[a] ^ state[b]
            state.append(word)
        return tuple(state[k] for k in self.outputs)


def priority_network():
    """The four valid/encoded stages at WIDTH=16, with MSB priority."""
    chip = Network(DESIGNS[0])
    valid = []
    words = []
    for i in range(8):
        a = 2 * i
        valid.append(chip.label(f"stage_valid[0][{i}]", chip.gate("or", a, a + 1)))
        words.append([chip.label(f"stage_enc[0][{i}]", chip.gate("and", a + 1, a + 1))])
    for level in (1, 2, 3):
        next_valid, next_words = [], []
        for i in range(len(valid) // 2):
            a = 2 * i
            guard = valid[a + 1]
            next_valid.append(
                chip.label(f"stage_valid[{level}][{i}]", chip.gate("or", valid[a], guard))
            )
            out = []
            for lo, hi in zip(words[a], words[a + 1], strict=True):
                out.append(
                    chip.gate(
                        "or", chip.gate("and", guard, hi), chip.gate("and", chip.invert(guard), lo)
                    )
                )
            # Separate buffer for the high encoded bit, which can be
            # forced without altering the guard's other fanout.
            out.append(chip.gate("and", guard, guard))
            next_words.append(
                [
                    chip.label(f"stage_enc[{level}][{i * (level + 1) + j}]", gate)
                    for j, gate in enumerate(out)
                ]
            )
        words, valid = next_words, next_valid
    chip.outputs = valid + words[0]
    # The upstream output_unencoded port is exactly (1 << output_encoded),
    # including when output_valid is low.
    for index in range(16):
        wire = chip.one
        for j, bit in enumerate(words[0]):
            wire = chip.gate("and", wire, bit if index >> j & 1 else chip.invert(bit))
        chip.outputs.append(wire)
    return chip


def arithmetic_network(name, text):
    """Only the operators used in the four reviewed EvoApproxLib files."""
    chip = Network(name)
    wire = {f"{pin}[{j}]": i * 8 + j for i, pin in enumerate(("A", "B")) for j in range(8)}

    def put(target, gate):
        require(target not in wire, f"duplicate {target}")
        wire[target] = chip.label(target, gate)

    def expression(rhs):
        if rhs in wire:
            return wire[rhs]  # aliases never become injectable sites
        if rhs.startswith("~"):
            tail = rhs[1:]
            return chip.invert(expression(tail[1:-1] if tail.startswith("(") else tail))
        a, op, b = rhs.split()
        return chip.gate({"&": "and", "|": "or", "^": "xor"}[op], wire[a], wire[b])

    counts = [0, 0]
    module = text.split("module " + name, 1)[1].split("endmodule", 1)[0]
    for line in map(str.strip, module.splitlines()):
        if line.startswith("assign "):
            counts[0] += 1
            target, expr = line[7:-1].split(" = ")
            if expr in wire:
                require(target not in wire, "duplicate alias")
                wire[target] = wire[expr]
            else:
                put(target, expression(expr))
        elif line.startswith("PDKGEN"):
            counts[1] += 1
            op = line.split()[0][6:]
            pins = dict(re.findall(r"\.(\w+)\((N\[\d+\])\)", line))
            args = [wire[pins[p]] for p in "ABC" if p in pins]
            if op in ("FAX1", "HAX1"):
                x, y = args[:2]
                u = chip.gate("xor", x, y)
                v = chip.gate("and", x, y)
                if op == "FAX1":
                    z = args[2]
                    u = chip.gate("xor", u, z)
                    v = chip.gate("or", v, chip.gate("and", z, chip.gate("or", x, y)))
                put(pins["YS"], u)
                put(pins["YC"], v)
            else:
                if op == "AND2X1":
                    v = chip.gate("and", *args)
                elif op == "OR2X1":
                    v = chip.gate("or", *args)
                elif op == "INVX1":
                    v = chip.invert(*args)
                elif op == "BUFX2":
                    v = chip.gate("and", args[0], args[0])
                elif op == "NOR2X1":
                    v = chip.invert(chip.gate("or", *args))
                elif op == "NAND3X1":
                    v = chip.invert(chip.gate("and", args[2], chip.gate("and", *args[:2])))
                else:
                    raise ValueError(op)
                put(pins["Y"], v)
    require(
        counts[0] == module.count("assign ") and counts[1] == module.count("PDKGEN"),
        "missed expression",
    )
    width = 9 if name.startswith("add") else 16
    chip.outputs = [wire[f"O[{j}]"] for j in range(width)]
    return chip


def device(name):
    text = source(name)
    return priority_network() if name == DESIGNS[0] else arithmetic_network(name, text)
