"""Test real inputs, action timing and the least evidence for every individual name."""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import cache
import json
from pathlib import Path

from .data import DEFAULT, HERE, audit, register, report, rows, specifications
from .forest import require, verify_swap, word_table
from .physical import validate
from .proofs import individual
from .values import analyze


def late_counts(ordinary, x, y):
    """Choose two ordinary tests first. The two settings still have identical live names."""

    @cache
    def last(s):
        if not s:
            return 0, 0
        no_e = 2 * max(((s & c).bit_count() == 1) + ((s & ~c).bit_count() == 1) for c in ordinary)
        with_e = 0
        for a, b in ((s & x, s & y), (s & ~x, s & ~y)):
            if (a | b).bit_count() == 1:
                with_e += a.bit_count() + b.bit_count()
        return no_e, max(no_e, with_e)

    # A noninformative reading can stand in for a stop when counting successes.
    plans = []
    for first in ordinary:
        gains = []
        for pool in (first, first ^ 65535):
            pairs = [
                tuple(a + b for a, b in zip(last(pool & c), last(pool & ~c), strict=True))
                for c in ordinary
                if c != first
            ]
            gains.append(tuple(map(max, zip(*pairs, strict=True))))
        plans.append(tuple(map(sum, zip(*gains, strict=True))))
    last.cache_clear()
    return tuple(map(max, zip(*plans, strict=True)))


def timing(sample, prices):
    never = late = necessary = early = 0
    for row in sample:
        cols = row["columns"]
        e = row["placement"]["slot"]
        for j, key in enumerate("yz"):
            a, b = late_counts(cols["base"], cols["x"][e], cols[key][e])
            top = max(row["forced"][j])
            require(a <= b <= top, "invalid value from postponing the sensor")
            never += a
            late += b
            necessary += int(a < top)
            early += int(b < top)
    observed = {
        "never": never,
        "third_only": late,
        "e_necessary": necessary,
        "value_before_third": early,
    }
    require(
        all(v == (prices["wins"] | prices["strict"])[k] for k, v in observed.items()),
        "timing counts changed",
    )
    return observed


def transformation(row):
    """Relabel specimens, reorder and flip tests, then exchange arrangements."""
    original = analyze(row)
    changed = deepcopy(row)
    for key in "xyz":
        columns = []
        for j, v in enumerate(reversed(row["columns"][key])):
            w = sum(((v >> i) & 1) << (15 - i) for i in range(16))
            columns.append(w ^ (65535 if j % 2 == 0 else 0))
        changed["columns"][key] = columns
    changed["placement"]["slot"] = 6 - row["placement"]["slot"]
    changed["forced"] = [part[::-1] for part in row["forced"]]
    result = analyze(changed)
    result["forced"] = tuple(q[::-1] for q in result["forced"])
    require(result == original, "symmetry failed", row["id"])

    alt = deepcopy(row)
    alt["columns"]["y"], alt["columns"]["z"] = row["columns"]["z"], row["columns"]["y"]
    alt["forced"].reverse()
    swapped = analyze(alt)
    for key in ("pooled", "ceilings", "known", "geometry", "policies", "feedback"):
        require(swapped[key] == original[key], "arrangement exchange", key)
    for key in ("forced", "optimal", "exposure"):
        require(swapped[key][::-1] == original[key], "arrangement order", key)


def controls(root):
    rejections = {}

    def reject(tag, fn, *args):
        try:
            fn(*args)
        except ValueError as error:
            rejections[tag] = error.args[0]
        else:
            raise ValueError("accepted corrupted input", tag)

    timing_checks = {}
    evidence = {}
    prices = json.loads((HERE / "values.json").read_bytes())
    ids = []
    for cohort, spec in specifications().items():
        sample, ledger, _ = rows(root, cohort)
        timing_checks[cohort] = timing(sample, prices[cohort])
        evidence[cohort] = individual(sample, prices[cohort])
        row = sample[0]
        validate(row, spec)
        transformation(row)
        ids.append(row["id"])
        if cohort not in ("train", "aperture"):
            continue
        e = row["placement"]["slot"]
        replacements = (
            (
                "probe",
                "placement",
                ("base", "invert", 0),
                1 - row["placement"]["base"]["invert"][0],
            ),
            ("slot", "placement", ("slot",), (e + 1) % 7),
            ("inflated score", "forced", (0, 0), 32),
            ("identity", "system", (), "0" * 64),
            ("prediction", "columns", ("z", e), row["columns"]["z"][e] ^ 1),
            ("calibration", "placement", ("alternative",), row["placement"]["arms"]["right"]),
        )
        for kind, field, path, new in replacements:
            altered = deepcopy(row)
            part = altered
            target = field
            for k in path:
                part, target = part[target], k
            part[target] = new
            reject(cohort + " " + kind, validate, altered, spec)
        x, y, z = (word_table(row["columns"][key]) for key in "xyz")
        reject(cohort + " missing swap", verify_swap, (x, y, y), e)
        reject(
            cohort + " changed ordinary test",
            verify_swap,
            (x, y, (z[0] ^ (1 << ((e + 1) % 7)), *z[1:])),
            e,
        )

        devices, cuts = set(), set()
        require(register(row, devices, cuts), "first use")
        require(not register(dict(row, system="new"), devices, cuts), "relabeling bypass")
        require(not register(dict(row, invariants={"x": "new"}), devices, cuts), "apparatus reuse")

        cutoff = row["seed"] - spec["start"] + 1
        short = ledger[:cutoff]
        audit([row], short, spec, cohort)
        for kind, seed, gaps, tag in (
            ("order", row["seed"] + 1, short[-1][1], row["id"]),
            ("continued", row["seed"], [1, 1], row["id"]),
            ("unearned", row["seed"], [0], row["id"]),
            ("false collision", row["seed"], short[-1][1], "collision"),
        ):
            reject(
                cohort + " " + kind, audit, [row], short[:-1] + [[seed, gaps, tag]], spec, cohort
            )
    return dict(symmetries=ids, rejections=rejections, timing=timing_checks, individual=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    output = controls(args.root)
    report(output, "controls.json", args.print)
    if not args.print:
        print(
            f"Symmetries passed on six instruments. Rejected {len(output['rejections'])} alterations."
        )


if __name__ == "__main__":
    main()
