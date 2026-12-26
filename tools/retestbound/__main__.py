"""Verify a sharp four-purchase example, parity controls and addressed designs."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from probefork import FlagChallenge, Panel, RetestView
from probefork.realize import circuit, grating
from tools.resetcheck.solver import adaptive, batches
from . import witness


def check(value, *message):
    if not value:
        raise ValueError(*message)


def fit(rows, width, b):
    # Independently optimized without any information about the path construction.
    check(Counter((w, y) for w, x, y, z in rows) == Counter((w, z) for w, x, y, z in rows),
          "changed single-setting response law")
    zero = (0, F(1, 2), F(1, 2))
    check(all(scores == zero for scores in adaptive(rows, width, b, frozen=True)), "frozen law")
    return adaptive(rows, width, b), batches(rows, width, b)


def sharp(aligned=False, external=False):
    data = list(witness.rows(aligned))
    width = len(data[0])-4
    gates = fields = None
    if external:
        from tools import verilog_replay, optical_replay
        gates, fields = verilog_replay.replay, optical_replay.replay
    check(witness.devices(circuit, aligned, gates) == witness.devices(grating, aligned, fields),
          "device mismatch")
    rows = [(sum(bit << i for i, bit in enumerate(row[:width])), *row[-3:]) for row in data]
    trees, lists = fit(rows, width, 4)
    a, g, h = trees[-1]
    f = lists[-1][0][0]
    check(a == F(7, 2*len(rows)) and f == F(3, 2*len(rows)) and a/f == F(7, 3),
          "incorrect gap", a, f)
    fixed_guess = lists[-1][0][1]
    check(fixed_guess == (F(5, 7) if aligned else F(2, 3)), "best guess at fixed coverage")
    check(h == max(v for p, v in lists[-1]) == F(3, 4), "best guess")
    if aligned:
        check(g == h == max(v for p, v in lists[-1]), "loss of simultaneous attainment")
    else:
        check(g < h, "missing tradeoff")
    # Independently simulate the explicit policy on the entire finite prior.
    total = certified = 0
    for i, (word, x, y, z) in enumerate(rows):
        for arm, other in enumerate((y, z)):
            for draws in product((0, 1), repeat=3):
                total += 1
                e, second, third = ((x, other)[s] for s in draws)
                if e != second:
                    j = 1 + (word & 1)
                    label = (1 if aligned else 1-(word & 1)) if word & (1 << j) else None
                elif second != third and word & 8:
                    label = 1
                else:
                    label = None
                if label is not None:
                    check(label == arm, "false proof", i, arm, draws)
                    certified += 1
    check(F(certified, total) == a, "policy", certified, total)
    return dict(names=len(rows), worlds=total, identified=certified, adaptive=str(a),
                fixed=str(f), ratio=str(a/f), guess_at_optimum=str(g), best_guess=str(h),
                fixed_guess_at_optimum=str(fixed_guess))


def flag_rows(k):
    """Construct by address, including auxiliary rows with both orientations."""
    for a in range(1 << k):
        p = a.bit_count() % 2
        for x in range(2):
            yield a, x, x ^ p, 1 ^ x ^ p
        for g in range(2):
            x = p ^ g
            yield a | (g << k) | (1 << (k+1+a)), x, 1-x, 1-x


def flags(k, external):
    rows = list(flag_rows(k))
    problem = FlagChallenge(k)
    width = k+1+(1 << k)
    readings = [[(w >> j) & 1 for j in range(width)] + [x, y, z] for w, x, y, z in rows]
    check(problem.names == len(readings), "wrong name count")
    for kind in ("grating", "circuit"):
        a, b = problem.families(kind)
        a.check()
        b.check()
        obj = a.left.as_dict()
        for variant in (a.right, b.right):
            obj["probes"].append(variant.as_dict()["probes"][-1])
            obj["invert"].append(0)
        check([list(r) for r in Panel.from_dict(obj).compile().rows()] == readings, kind, k)
        if external:
            from tools import optical_replay, verilog_replay
            checker = optical_replay if kind == "grating" else verilog_replay
            check(checker.replay(obj) == readings, "external simulation", k, kind)
    horizon = k+6
    trees, fixed = fit(rows, width, horizon)
    for b in range(horizon+1):
        optimal, menu = RetestView(k, b, design="flags").optima()
        check(trees[b] == (optimal.identified, optimal.guessing, optimal.guessing), "trees", k, b)
        check(fixed[b] == [(v.identified, v.guessing) for v, _ in reversed(menu)], "lists", k, b)
    b = k+3
    a, _, guess = trees[b]
    f = fixed[b][0][0]
    check(a == F(1, 8) and a/f == 1 << k and guess == F(11, 16), "gap", k)
    return dict(order=k, names=len(rows), horizon=horizon, budget=b, adaptive=str(a), fixed=str(f),
                best_guess=str(guess), ratio=str(a/f),
                readings=sha256(json.dumps(readings).encode()).hexdigest())


def proof_bound():
    # Remaining coefficients after the leading contribution of 1.
    check(F(1, 8)+F(1, 28) < F(1, 6), "three ordinary purchases")
    check(F(1, 8)+F(1, 36)+F(1, 120) < F(1, 6), "tail")
    return str((1+F(1, 4)/(2*(1-F(1, 4)))))


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", action="store_true", help="also run Icarus and direct diffraction")
    p.add_argument("--print", action="store_true", help="print the receipt instead of comparing")
    args = p.parse_args()
    result = dict(bound=proof_bound(), sharp=sharp(False, args.devices),
                  aligned=sharp(True, args.devices), flags=[flags(k, args.devices) for k in (2, 3)])
    if args.print:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        saved = Path(__file__).with_name("receipt.json")
        check(result == json.loads(saved.read_bytes()), "receipt")
        print("Exact ratio 7/3 at budget four and both flag frontiers verified.")


if __name__ == "__main__":
    run()
