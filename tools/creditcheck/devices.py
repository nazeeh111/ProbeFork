"""Optional integration exercise for the matched critical-weight witnesses.

This is separate from the NumPy audit and calls the package compilers.
Emit one usable family with --example circuit or --example optics.
"""

from __future__ import annotations

import argparse
import json

from .common import require
from .paired import pair
from .profiled import lift
from .utility import columns


def alternative(mask, grating):
    """Move a hole by one period, or exchange two stripes of the same pixel."""
    points = set(map(tuple, mask["sites"]))
    if grating:
        # Ordinary columns include y bits which are zero on every repeated
        # row. One such pixel in the four-stripe code uses two phases.
        period = 1 + max(y for _, y, _ in points)
        for i in range(0, max(x for x, _, _ in points) + 1, period):
            a = {(x, y, z) for x, y, z in points if i <= x < i + period}
            b = {(x, y, z) for x, y, z in points if i + period <= x < i + 2 * period}
            if not a or not b:
                continue
            shifted = {(x + period, y, z) for x, y, z in a} | {(x - period, y, z) for x, y, z in b}
            if a | b != shifted:
                return dict(sites=[list(q) for q in sorted((points - a - b) | shifted)])
    else:
        for x, y, z in sorted(points):
            for delta in (-4, 4):
                new = (x + delta, y, z)
                if abs(new[0]) <= 4 and new not in points:
                    return dict(sites=[list(q) for q in sorted((points - {(x, y, z)}) | {new})])
    raise ValueError("cannot construct distinct equal-response mask")


def make(name, b, standard, *, profiled=False, wide=False):
    from probefork import Table, Family
    from probefork.realize import circuit, aperture, grating

    if profiled or wide:
        # The joint compiler puts the detector after every ordinary test.
        a, z, width, control = lift(b - 3, wide)
        a, z = ([w >> 1 | ((w & 1) << (width - 1)) for w in rows] for rows in (a, z))
    else:
        a, z, width, control = pair(b, standard)
    left, right = columns(a, width), columns(z, width)
    joint = Table(len(a), tuple([*left, right[-1], control]))
    make_device = {"circuit": circuit, "optics": aperture, "grating": grating}[name]
    device, probes = make_device(joint)
    if name == "optics":
        device["apparatus"]["radius"] = 4
    if name != "circuit":
        seen = set()
        for i, words in enumerate(zip(a, z, strict=True)):
            if words in seen:
                device["hypotheses"][i] = alternative(device["hypotheses"][i], name == "grating")
            seen.add(words)
    unique = {json.dumps(row, sort_keys=True) for row in device["hypotheses"]}
    require(len(unique) == len(a), "physical candidates must be distinct")
    slot = width - 1
    old = dict(**device, probes=probes[:slot], invert=[0] * slot)
    arms = {k: [p, 0] for k, p in zip(("left", "right", "control"), probes[slot:], strict=True)}
    family = Family.from_dict(dict(base=old, slot=slot, arms=arms))
    family.check()
    expected = {"base": left[:-1], "left": left, "right": right, "control": [*left[:-1], control]}
    tables = {}
    for side, wanted in expected.items():
        t = getattr(family, side).compile()
        require(list(t.columns) == wanted, "device responses")
        tables[side] = [list(w) for w in t.rows()]
    return family, tables


def audit(verilog=False, *, profiled=False, wide=False):
    from tools.optical_replay import replay
    from tools.verilog_replay import replay_family

    checked = []
    for b, standard in ((3, True), (4, False)):
        names = ("circuit", "optics", "grating") if b == 3 else ("circuit", "grating")
        for name in names:
            family, truth = make(name, b, standard, profiled=profiled, wide=wide)
            if name == "circuit" and not verilog:
                continue
            if name == "circuit":
                other = replay_family(family.as_dict())
            else:
                other = {k: replay(getattr(family, k).as_dict()) for k in truth}
            require(other == truth, "physical replay disagrees")
            checked.append(
                dict(
                    b=b,
                    device=name,
                    rows=len(truth["left"]),
                    bits=sum(len(row) for side in truth.values() for row in side),
                )
            )
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    args = p.add_mutually_exclusive_group()
    args.add_argument("--example", choices=("circuit", "optics", "grating"))
    args.add_argument("--verilog", action="store_true")
    styles = p.add_mutually_exclusive_group()
    styles.add_argument(
        "--profiled", action="store_true", help="use the pair matching every fixed profile"
    )
    styles.add_argument("--wide", action="store_true", help="use the seven-test profile pair")
    opts = p.parse_args()
    value = (
        make(opts.example, 3, True, profiled=opts.profiled, wide=opts.wide)[0].as_dict()
        if opts.example
        else audit(opts.verilog, profiled=opts.profiled, wide=opts.wide)
    )
    print(json.dumps(value, indent=2))
