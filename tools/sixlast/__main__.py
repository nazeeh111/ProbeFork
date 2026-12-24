"""Verify witnesses, normalize counts and optionally rerun the full six-test search."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path

from tools.rowcheck.minimum import arms, changes, interval, unchanged
from tools.rowcheck.verify import ids

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = HERE / "records.txt"
DATA = HERE / "summary.json"
METRICS = ("forced", "value", "common", "ratio")


def require(ok, why):
    if not ok:
        raise ValueError(why)


@cache
def forms():
    pairs = [(f, g) for f in changes() for g in unchanged(f)]
    require(len(pairs) == 21, "wrong singleton list")
    return pairs


def inputs():
    return "".join(
        " ".join(
            str(sum(1 << x for x, b in t.items() if b == sign)) for t in (f, g) for sign in (-1, 1)
        )
        + "\n"
        for f, g in forms()
    )


def exhaustive():
    out = ROOT / "work" / "sixlast"
    out.mkdir(parents=True, exist_ok=True)
    binary = out / f"six-{os.getpid()}"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-pedantic",
            str(HERE / "exhaust.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return subprocess.run(
        [str(binary)], input=inputs(), text=True, stdout=subprocess.PIPE, check=True
    ).stdout


def forced(words):
    """An explicit, labeled tree recurrence independent of the C++ lookup."""

    def value(live, remaining):
        if len(live) <= 1:
            return len(live)
        if not remaining:
            return 0
        return max(split(live, remaining, j) for j in range(6))

    def split(live, remaining, j):
        yes = tuple(x for x in live if x >> j & 1)
        if not yes or len(yes) == len(live):
            return value(live, remaining - 1)
        no = tuple(x for x in live if not x >> j & 1)
        return value(yes, remaining - 1) + value(no, remaining - 1)

    return [split(words, 3, j) for j in range(6)]


def scores(left, right):
    a, b = max(left), max(right)
    require(a == b or 0 < min(a, b) <= max(a, b) <= 8, "invalid ratio")
    return {
        "forced": max(abs(x - y) for x, y in zip(left, right, strict=True)),
        "value": abs(a - b),
        "ratio": 0 if a == b else 840 * abs(a - b) // min(a, b),
        "common": a + b - max(x + y for x, y in zip(left, right, strict=True)),
    }


@cache
def witness(index, d):
    f, g = forms()[index - 1]
    require(0 <= d < 1 << 32 and all(not d >> x & 1 for x in (*f, *g)), "bad placement")
    # Use a different alignment test. In the interval from any singleton
    # to a selected doubleton, if there is no OTHER doubleton, that
    # doubleton has to have the singleton's color. Color all others blue.
    flip = sum(1 << z for z in ids(d) if any(interval(x, z) & d == 1 << z for x in f))
    a, b = arms(f, g, d, flip)
    require(len(a) == len(b) == len(set(a)) == len(set(b)), "duplicate complete response")
    require(all((x ^ y) in (0, 32) for x, y in zip(a, b, strict=True)), "ordinary tests")
    for mask in range(64):
        ca, cb = [Counter(w & mask for w in words) for words in (a, b)]
        require(mask.bit_count() > 2 or ca == cb, "different labeled laws")
        require(sorted(ca.values()) == sorted(cb.values()), "different profile")
        require(
            all((ca[x & mask] == 1) == (cb[y & mask] == 1) for x, y in zip(a, b, strict=True)),
            "different fixed diagnoses",
        )
    values = [forced(words) for words in (a, b)]
    cols = [
        sum(((w >> j) & 1) << i for i, w in enumerate(words))
        for words, j in [*((a, j) for j in range(6)), (b, 5)]
    ]
    return {
        "n": len(a),
        "index": index,
        "d": d,
        "columns": cols,
        "vectors": values,
        **scores(*values),
    }


def summarize(raw):
    summary = {}
    counts = Counter()
    maxima = {}
    seen = set()
    complete = {}
    winners = set()
    for line in raw.splitlines():
        i, n, count, *more = map(int, line.split())
        require(1 <= i <= 21 and 0 <= n <= 64 and (i, n) not in seen, "bad result index")
        seen.add((i, n))
        if not n:
            f, g = forms()[i - 1]
            require(count == 1 << (32 - len(f) - len(g)), "skipped placements")
            require(more == [counts[i]], "coverage mismatch")
            complete[i] = count
            continue
        require(
            i not in complete and 0 < count and len(more) == 4 * len(METRICS), "malformed record"
        )
        counts[i] += count
        total = summary.setdefault(n, {"matched": 0, **{k: [0, -1, 0] for k in METRICS}})
        total["matched"] += count
        for j, key in enumerate(METRICS):
            different, peak, ties, d = more[j * 4 : j * 4 + 4]
            require(0 <= different <= count and 1 <= ties <= count, "wrong multiplicity")
            require(
                (0 < ties <= different and peak > 0) or (different == peak == 0 and ties == count),
                "inconsistent maximum",
            )
            winners.add((i, d))
            w = witness(i, d)
            require((n, peak) == (w["n"], w[key]), "witness does not realize the maximum")
            hist = total[key]
            hist[0] += different
            if peak > hist[1]:
                hist[1:] = [peak, 0]
            if peak == hist[1]:
                hist[2] += ties
            rate = Fraction(peak, (2 if key == "common" else 1) * n)
            if key == "ratio":
                rate = 1 + Fraction(peak, 840)
            if (
                key not in maxima
                or rate > Fraction(maxima[key]["fraction"])
                or (rate == Fraction(maxima[key]["fraction"]) and n < maxima[key]["witness"]["n"])
            ):
                maxima[key] = {"fraction": str(rate), "witness": w}
    require(set(complete) == set(range(1, 22)), "missing terminal record")
    old = json.loads((HERE.parent / "rowcheck/evidence/decision.json").read_text())["census"]
    current = {
        str(n): {
            "profiles": t["matched"],
            "different_forced": t["forced"][0],
            "gaps": t["value"][0],
            "disjoint": t["common"][0],
        }
        for n, t in summary.items()
        if n <= old["through"]
    }
    require(current == old["by_population"], "different from the earlier finite census")
    require(all(t["ratio"][0] == t["value"][0] for t in summary.values()), "ratio totals")
    return {
        "input_scale_for_ratio_minus_one": 840,
        "inputs_sha256": sha256(inputs().encode()).hexdigest(),
        "records_sha256": sha256(raw.encode()).hexdigest(),
        "assignments": len(complete),
        "placements": sum(complete.values()),
        "matched": sum(counts.values()),
        "witnesses_replayed": len(winners),
        "by_population": dict(sorted(summary.items())),
        "maximal_rates": maxima,
        "fields": ["nonzero", "largest_numerator", "multiplicity_at_maximum"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true", help="enumerate all placements with C++17")
    p.add_argument("--records", type=Path, default=RAW, help="enumeration records to check")
    p.add_argument("--print", action="store_true", dest="emit", help="print summary JSON")
    args = p.parse_args()
    raw = args.records.read_text()
    if args.rebuild:
        require(raw == exhaustive(), "C++ enumeration changed")
    data = summarize(raw)
    text = json.dumps(data, indent=2) + "\n"
    if args.emit:
        sys.stdout.write(text)
    else:
        require(text == DATA.read_text(), "stale summary")
        print(
            data["placements"],
            "placements,",
            data["matched"],
            "matches,",
            data["witnesses_replayed"],
            "distinct witnesses checked",
        )
        for metric, result in data["maximal_rates"].items():
            print(metric, result["fraction"], "at n =", result["witness"]["n"])
