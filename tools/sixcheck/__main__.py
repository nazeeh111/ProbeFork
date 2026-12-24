"""Verify the six-test spectrum, optionally recount it and compare a second census."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import NamedTuple

from .patterns import candidates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ("forced", "value", "common", "ratio")
SCALE = lcm(*range(1, 9))


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Outcome(NamedTuple):
    n: int
    low: int
    high: int
    forced: int
    common: int

    def rate(self, key):
        if key == "ratio":
            return Fraction(self.high, self.low) if self.low else None
        if key == "value":
            return Fraction(self.high - self.low, self.n)
        if key == "forced":
            return Fraction(self.forced, self.n)
        if key == "common":
            return Fraction(self.common, 2 * self.n)
        raise KeyError(key)

    def field(self, key):
        """Convert to the other census's integer fields only for the comparison."""
        if key == "ratio":
            # A tie is recorded as zero excess even when both values vanish.
            r = self.rate(key)
            excess = (r - 1) * SCALE if r is not None else Fraction(0)
            check(excess.denominator == 1, "inexact excess encoding")
            return excess.numerator
        if key == "value":
            return self.high - self.low
        return getattr(self, key)


def materialize(code, doubles, flipped):
    check(0 <= doubles < 1 << 32 and flipped & ~doubles == 0, "bad alignment")
    left, right = [], []
    for site, symbol in enumerate(code):
        if doubles >> site & 1:
            check(symbol == ".", "occupied doubleton site")
            left.extend((site, site + 32))
            pair = (site, site + 32)
            right.extend(pair[::-1] if flipped >> site & 1 else pair)
        elif symbol != ".":
            left.append(site + 32 * symbol.isupper())
            right.append(site + 32 * (symbol in "aB"))
    return left, right


# Every two-level continuation following a particular first answer. A test
# may recur on *different* branches, never twice on one path.
PLANS = [
    [
        (j, x, y)
        for j in range(6)
        if j != i
        for x in range(6)
        if x not in (i, j)
        for y in range(6)
        if y not in (i, j)
    ]
    for i in range(6)
]


def prescribed(words):
    """Try all 80 continuations on each first answer using bitsets of row names."""
    cols = [sum(1 << i for i, w in enumerate(words) if w >> j & 1) for j in range(6)]
    all_rows = (1 << len(words)) - 1

    def leaves(rows, test):
        return ((rows & cols[test]).bit_count() == 1) + ((rows & ~cols[test]).bit_count() == 1)

    def branch(i, rows):
        return max(leaves(rows & ~cols[j], x) + leaves(rows & cols[j], y) for j, x, y in PLANS[i])

    return [branch(i, all_rows ^ c) + branch(i, c) for i, c in enumerate(cols)]


def replay(left, right, vectors):
    """Validate a witness with the literal fixed-batch conditions on all 64 masks."""
    n = len(left)
    check(1 <= n == len(right) <= 64, "invalid population")
    check(len(set(left)) == len(set(right)) == n, "duplicate full words")
    check(all((x ^ y) in (0, 32) for x, y in zip(left, right, strict=True)), "ordinary test")
    for mask in range(64):
        a, b = [Counter(w & mask for w in arm) for arm in (left, right)]
        check(mask.bit_count() > 2 or a == b, f"labeled counts on mask {mask}")
        check(sorted(a.values()) == sorted(b.values()), f"profile on mask {mask}")
        for x, y in zip(left, right, strict=True):
            check((a[x & mask] == 1) == (b[y & mask] == 1), f"diagnosis on mask {mask}")
    x, y = map(prescribed, (left, right))
    check(vectors == [x, y], "prescribed scores")
    a, b = max(x), max(y)
    first = {j for j in range(6) if x[j] == a}
    second = {j for j in range(6) if y[j] == b}
    forced = max(abs(x[j] - y[j]) for j in range(6))
    common = a + b - max(x[j] + y[j] for j in range(6))
    check((common > 0) == first.isdisjoint(second), "tie handling")
    return Outcome(n, min(a, b), max(a, b), forced, common)


def read_spectrum(raw, patterns):
    forms = {}
    bins = {}
    for line in raw.splitlines():
        tag, *fields = line.split()
        if tag == "P":
            code, *counts = fields
            total, visited, profiles, matches = map(int, counts)
            check(code not in forms and total == 1 << code.count("."), "placement count")
            check(0 <= matches <= profiles <= visited <= total, "invalid pruning counts")
            forms[code] = (total, visited, profiles, matches)
        else:
            check(tag == "S" and len(fields) == 11, "invalid spectrum row")
            outcome = Outcome(*map(int, fields[:5]))
            count = int(fields[5])
            code, doubles, flipped, x, y = fields[6:]
            check(code in forms and outcome not in bins and count > 0, "invalid bin")
            rows = materialize(code, int(doubles), int(flipped))
            actual = replay(*rows, [list(map(int, s)) for s in (x, y)])
            check(actual == outcome, f"wrong bin for {code}")
            bins[outcome] = count
    check(list(forms) == patterns, "different singleton assignments")
    totals = tuple(map(sum, zip(*forms.values(), strict=True)))
    check(sum(bins.values()) == totals[-1], "different numbers of matches")
    return totals, bins


def maximum(bins, key):
    rates = {o: o.rate(key) for o in bins if key != "ratio" or o.low}
    peak = max(rates.values())
    at_peak = [o for o, value in rates.items() if value == peak]
    return peak, min(o.n for o in at_peak), sum(bins[o] for o in at_peak)


def fields_by_population(bins, metrics):
    hist = defaultdict(lambda: {key: Counter() for key in metrics})
    for o, frequency in bins.items():
        for key in metrics:
            hist[o.n][key][o.field(key)] += frequency
    out = {}
    for n, values in hist.items():
        count = values["forced"].total()
        record = {"matched": count}
        for key, h in values.items():
            largest = max(h)
            record[key] = [count - h[0], largest, h[largest]]
        out[str(n)] = record
    return out


def compare(reference, patterns, totals, bins):
    """No reference data or code participates in producing the counts."""
    other = json.loads(reference.read_text())
    check(other["assignments"] == len(patterns), "assignment count")
    check(other["placements"] == totals[0] and other["matched"] == totals[-1], "coverage")
    metrics = METRICS if "input_scale_for_ratio_minus_one" in other else METRICS[:3]
    if "ratio" in metrics:
        check(other["input_scale_for_ratio_minus_one"] == SCALE, "wrong ratio scale")
    observed = fields_by_population(bins, metrics)
    expected = other["by_population"]
    check(set(observed) == set(expected), "population coverage")
    for n in observed:
        check(observed[n] == expected[n], f"census disagreement at N={n}")
    for key in metrics:
        best, first, _ = maximum(bins, key)
        entry = other["maximal_rates"][key]
        w = entry["witness"]
        check(Fraction(entry["fraction"]) == best and w["n"] == first, f"wrong {key} maximum")
        cols = w["columns"]
        check(len(cols) == 7 and all(0 <= c < 1 << first for c in cols), "column outside rows")
        rows = [
            [sum(((c >> i) & 1) << j for j, c in enumerate(cs)) for i in range(first)]
            for cs in (cols[:6], cols[:5] + cols[6:])
        ]
        outcome = replay(*rows, w["vectors"])
        check(outcome in bins and outcome.rate(key) == best, f"invalid {key} witness")
        check(all(outcome.field(k) == w[k] for k in metrics), f"witness fields for {key}")
    print(f"Agrees on all populations, {len(metrics)} metrics and all reported maximum witnesses.")


def recount(patterns):
    work = ROOT / "work" / "sixcheck"
    work.mkdir(parents=True, exist_ok=True)
    binary = work / f"enumerate-{os.getpid()}"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            str(HERE / "enumerate.cpp"),
            "-o",
            str(binary),
        ],
        env={**os.environ, "TMPDIR": str(work)},
        check=True,
    )
    return subprocess.check_output([str(binary)], text=True, input="\n".join(patterns) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recount", action="store_true", help="rebuild all bins with C++17")
    parser.add_argument("--reference", type=Path, help="compare a sixlast summary.json")
    parser.add_argument("--table", action="store_true", help="print per-population counts")
    args = parser.parse_args()
    stats, patterns = candidates()
    raw = (HERE / "spectrum.txt").read_text()
    if args.recount:
        check(recount(patterns) == raw, "spectrum changed after recount")
    totals, bins = read_spectrum(raw, patterns)
    print(
        f"{stats[0]} ordered changes, {stats[1]} orbits, {stats[2]} completions, "
        f"{len(patterns)} candidate patterns"
    )
    print(
        f"{totals[0]} placements, {totals[2]} matching profiles, "
        f"{totals[3]} named matches, {len(bins)} spectrum witnesses"
    )
    excluded = sum(c for o, c in bins.items() if not o.low)
    print(f"Ratios exclude {excluded} records with two zero optima.")
    for key in METRICS:
        rate, n, ties = maximum(bins, key)
        print(f"{key:>6}  max {rate!s:>4}  first N={n}  ties={ties}")
    if args.table:
        print("N matched forced value common positive ratio ratio_ties")
        by_n = fields_by_population(bins, METRICS[:3])
        for n, data in sorted(by_n.items(), key=lambda x: int(x[0])):
            pos = {o: c for o, c in bins.items() if o.n == int(n) and o.low}
            best, _, ties = maximum(pos, "ratio") if pos else ("-", 0, 0)
            print(
                n,
                data["matched"],
                *(data[k][0] for k in METRICS[:3]),
                sum(pos.values()),
                best,
                ties,
            )
    if args.reference:
        compare(args.reference, patterns, totals, bins)


if __name__ == "__main__":
    main()
