"""Two physically realized refinements with matching ceilings and different incentives."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from probefork import Family, Oracle, Panel, Table
from probefork.realize import aperture, grating, realize
from tools.optical_replay import replay as optical_response
from tools.verilog_replay import replay as circuit_response

from .demo import play
from .incentives import explicit, optimize
from .penalties import attainable, singleton_reader, strategy, tabulate
from .portable import JointPolicy
from .study import ARMS, emit, json_text, require


def pair(b):
    """Columns y, z, A, B, C. C is a control constant on every base class."""
    if not 3 <= b <= 12:
        raise ValueError("explicit construction supports budgets 3 through 12")
    m = 1 << (b - 1)
    words = []
    for y in range(m):
        a = y.bit_count() % 2
        for z in (0, 1, 1):
            alternative = a ^ z
            control = ((y & 1) ^ z) | int(y == 2 and z == 0)
            code = y + z * m + ((a + 2 * alternative + 4 * control) << b)
            words.append(code)
    words.append(3 << b)  # the extra row at y=0,z=0
    return tabulate(words, b + 3)


def plates(t, *, stripes=False):
    """Different physical masks for the two copies of every z=1 word.

    A spare detector is used only for the realizability check. No
    purchased action in the experiment can read this detector.
    """
    b = t.m - 3
    tag = sum(1 << i for i in range(2, t.n - 1, 3))
    enhanced = Table(t.n, (*t.columns[:b], tag, *t.columns[b:]))
    device, probes = (grating if stripes else aperture)(enhanced)
    data = dict(**device, probes=probes, invert=[0] * enhanced.m)
    extra = Panel.from_dict(data)
    expected = [list(w) for w in enhanced.rows()]
    require(
        len(set(enhanced.rows())) == enhanced.n,
        "unused detector must distinguish the masks",
    )
    require(
        extra.compile() == enhanced and optical_response(data) == expected,
        "plate mismatch",
    )
    masks = [tuple(sorted(map(tuple, row["sites"]))) for row in device["hypotheses"]]
    require(
        len(set(masks)) == len(masks)
        and len({len(mask) for mask in masks}) == 1
        and all(w == 1 for mask in masks for _, _, w in mask),
        "need distinct equal-area positive apertures",
    )
    base = Panel.from_dict(dict(**device, probes=probes[:b], invert=[0] * b))
    arms = {
        key: [probe, 0]
        for key, probe in zip(
            ("left", "right", "control"), probes[b + 1 :], strict=True
        )
    }
    family = Family.from_dict(dict(base=base.as_dict(), arms=arms, slot=b))
    family.check()
    for j, arm in enumerate(("left", "right", "control")):
        table = Table(t.n, (*t.columns[:b], t.columns[b + j]))
        require(getattr(family, arm).compile() == table, "extra detector in arm")
    return dict(family=family, withheld=probes[b], holes=len(masks[0]))


def histogram(t, width):
    row_size = {i: x.bit_count() for x in t.blocks for i in range(t.n) if x >> i & 1}
    return [
        Counter((row_size[i], tuple(t.read(i, j) for j in q)) for i in range(t.n))
        for q in combinations(range(t.m), width)
    ]


def expected(b, arm):
    m = 1 << (b - 1)
    if arm == "right":
        return [(3 * m - 2, m, 2 * (m - 1)), (3 * m - 1, m - 1, 2 * m)]
    return sorted(
        (3 * k + 2 * e - 1, k + 2 * e - 1, 2 * k)
        for e in range(2)
        for k in range(1 - e, m + 1 - e)
    )


def optimal_vectors(triples):
    return [
        max(pairs)
        for pairs in zip(
            *[((s, p - i), (p - i, s), (s, p), (p, s)) for s, p, i in triples],
            strict=True,
        )
    ]


def audit(b, unit, verilog):
    m = 1 << (b - 1)
    t = pair(b)
    chip = realize(t, "circuit")
    optic = plates(t)
    families = dict(circuit=chip, optics=optic["family"])
    for name in ("base", "left", "right", "control"):
        circuit = getattr(chip, name)
        table = circuit.compile()
        optical = getattr(optic["family"], name)
        matrix = list(map(list, table.rows()))
        require(
            optical.compile() == table
            and optical_response(optical.as_dict()) == matrix,
            "optical device disagrees",
        )
        if verilog:
            require(
                circuit_response(circuit.as_dict()) == matrix,
                "Verilog device disagrees",
            )
    a, other = chip.left.compile(), chip.right.compile()
    require(
        all(histogram(a, n) == histogram(other, n) for n in range(1, b))
        and histogram(a, b) != histogram(other, b),
        "wrong matching order",
    )
    result = {}
    for side in ARMS:
        panel = getattr(chip, side)
        table = panel.compile()
        triples = attainable(table, b, unit)
        require(
            triples == expected(b, side), "a deterministic tree violates the formula"
        )
        target = optimal_vectors(triples)
        measured = optimize(t.n, np.array([table.columns], np.uint32), [unit], b)[0, 0]
        require(
            target == list(explicit(table, unit, b))
            and measured.tolist() == [list(v) for v in target]
            and Oracle(table).value(b).solved == 3 * m - 1,
            "optimal values disagree",
        )
        # Give concrete policies achieving both objectives.
        coverage = strategy(panel, table, unit, b, lambda i, h: i)
        signed = strategy(panel, table, unit, b, lambda i, h: b if i == b - 1 else i)
        positive = strategy(
            panel,
            table,
            unit,
            b,
            lambda i, h: b if i == b - 1 and not any(r for _, r in h) else i,
        )
        require(
            coverage["total"][0] == target[0][0]
            and signed["total"][1] - signed["total"][2] == target[1][0]
            and positive["total"][1] == target[3][0],
            "constructive lower bounds",
        )
        deployed = [
            [play(unit, getattr(f, side), row, b) for row in range(t.n)]
            for f in families.values()
        ]
        require(
            deployed[0] == deployed[1], "joint actor changed when simulator changed"
        )
        scores = [x["result"]["reward"] for x in deployed[0]]
        actual = (
            sum(x["sufficient"] for x in deployed[0]),
            scores.count(1),
            scores.count(-1),
        )
        require(actual in triples, "actual policy omitted from exhaustive comparison")
        result[side] = dict(
            frontier=triples,
            optima=target,
            coverage=coverage,
            signed=signed,
            positive=positive,
            actual=actual,
            trajectories=deployed[0],
        )
        print(b, side, "signed", target[1], "actual (S,P,I)", actual, flush=True)
    return dict(
        budget=b,
        rows=t.n,
        orders=["S_R", "R_S", "S_P", "P_S"],
        withheld=optic["withheld"],
        openings=optic["holes"],
        families={k: v.as_dict() for k, v in families.items()},
        verilog=verilog,
        menus=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--verilog", action="store_true", help="require independent Verilog replay"
    )
    args = p.parse_args()
    record = json.loads((args.folder / "deploy/101.json").read_text())["count"]
    require(singleton_reader(record["params"]), "different reporter")
    player = JointPolicy(record)
    examples = [audit(b, player, args.verilog) for b in (3, 4)]
    if args.verilog:
        emit(args.folder / "conflict/paired.json", json_text(examples))


if __name__ == "__main__":
    main()
