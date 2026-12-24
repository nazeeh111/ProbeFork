"""Replay the minimum-row certificates and cross-check the independent tallies."""

import argparse
import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "work" / "row-release" / "reproduction"
SUITES = {
    "fourth": ("fourth.py", "twentyfour.cpp", "audit/recount.cpp"),
    "bounds": (
        "star.py",
        "verify.py",
        "clique.py",
        "strong.py",
        "lower_check.py",
        "threshold.py",
        "audit/arithmetic.py",
        "audit/large.py",
        "audit/cost.cpp",
        "audit/direct.cpp",
    ),
    "sparse": (
        "sparse.py",
        "sparse_verify.py",
        "sparse_seeds.cpp",
        "audit/sparse_tally.cpp",
        "audit/direct.cpp",
    ),
}
OUTPUTS = {"verify": "verified", "sparse": "sampled", "sparse_verify": "sparse_verified"}


def replay(name):
    """Compile into scratch space when needed, then compare the complete stdout."""
    source = HERE / name
    label = source.stem
    target = WORK / label
    expected = source.with_name(OUTPUTS.get(label, label) + ".txt")
    print(f"Running {name}", flush=True)
    if source.suffix == ".cpp":
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-pedantic", source, "-o", target],
            check=True,
            cwd=ROOT,
            env={**os.environ, "TMPDIR": str(WORK)},
        )
        command = [target, "13"] if label == "direct" else [target]
    else:
        command = [sys.executable, "-I", "-S", "-B", source]
    output = target.with_suffix(".txt")
    with output.open("wb") as out:
        subprocess.run(command, cwd=ROOT, check=True, stdout=out)
    actual = output.read_bytes()
    saved = expected.read_bytes()
    if actual != saved:
        diff = difflib.unified_diff(
            saved.decode().splitlines(keepends=True),
            actual.decode().splitlines(keepends=True),
            fromfile=str(expected.relative_to(ROOT)),
            tofile=str(output.relative_to(ROOT)),
        )
        raise SystemExit("".join(diff))
    return actual.decode().splitlines()


def fourth(results):
    """The main search uses bit indices. The recount uses one-bit masks."""
    original = results["twentyfour"]
    audit = results["recount"]
    assert audit[:3] == [
        "N=26 arm 0 forced 23 23 19 23 22 22 22 fixed 22",
        "N=26 arm 1 forced 22 22 19 22 22 22 22 fixed 22",
        "Shapes 768",
    ]
    assert len(original) == 21
    for line, other in zip(original, audit[4:], strict=True):
        i, j, total, matched, roots, gaps = map(int, re.findall(r"-?\d+", line))
        a, b, count, refined, paired, vectors, different = map(int, other.split())
        assert (i, j) == (a.bit_length() - 1, b.bit_length() - 1)
        assert (total, matched, roots, gaps) == (count, paired, vectors, different)
        assert paired <= refined <= count
    assert (count, refined, paired, vectors, different) == (11757312, 10453554, 475643, 0, 0)
    print("All 21 layouts agree. No value gap in 475,643 matched assignments.")


def bounds(results):
    for d in (1, 2, 3):
        values = [
            tuple(map(int, re.findall(r"(?:checked|tight|gaps)=(\d+)", row)))
            for row in results["cost"]
            if row.startswith(f"d={d} ")
        ]
        assert len(values) == (3 if d == 1 else 4)
        total, tight, gaps = map(sum, zip(*values, strict=True))
        if d <= 2:
            summary = f"d {d} cases {total} bound tight {tight} different {gaps}"
            assert summary in results["lower_check"]
        else:
            assert (total, tight, gaps) == (67108864, 67458, 21023888)

    for family, first in (("benefit", 4), ("earlier", 4), ("value", 5)):
        rows = [row for row in results["direct"] if row.startswith(family + " ")]
        assert [int(row.split()[1][2:]) for row in rows] == list(range(first, 14))
    print(
        "Regular costs agree through d=2. Independent direct solves cover all families through k=13."
    )


def sparse(results):
    primary = [s for s in results["sparse_seeds"] if s.startswith("changed ")]
    independent = [s for s in results["sparse_tally"] if s.startswith("changed ")]
    assert len(primary) == 5
    for line, other in zip(primary, independent, strict=True):
        if line.startswith("changed 4 "):
            # The minimum-volume proof covers the five omitted r values.
            line += " 0 0 0 0 0"
        assert line == other
    assert results["sparse_tally"][-1] == "ordered total 19590876"
    seeds = [s for s in results["direct"] if s.startswith("seed ")]
    assert len(seeds) == 40
    # Link the C++ seed IDs to the named Python materializations. For these
    # five seeds the pure support can be completely identified at every r.
    names = ("spectrum", "switch", "reversal", "six-changed", "eight-changed")
    volumes = (4, 4, 4, 6, 8)
    for position, row in enumerate(seeds):
        i, r, n, a, b, u, v = map(int, re.findall(r"\d+", row))
        assert (i, r) == divmod(position, 8)
        assert u == v == volumes[i] << r
        if r <= 3:
            line = f"{names[i]} auxiliary bits {r} N {n} certified {(a, b)}"
            assert line in results["sparse_verify"]
    print("Sparse counts agree for 19,590,876 ordered pairs and the five materialized seeds.")


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["all", *SUITES], default="all", nargs="?")
    suite = parser.parse_args().suite
    WORK.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, compare in (("fourth", fourth), ("bounds", bounds), ("sparse", sparse)):
        if suite not in (name, "all"):
            continue
        for source in SUITES[name]:
            label = Path(source).stem
            if label not in results:
                results[label] = replay(source)
        compare(results)
    print(f"{len(results)} complete outputs match the references.")


if __name__ == "__main__":
    main()
