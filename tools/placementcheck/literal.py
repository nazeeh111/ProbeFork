"""Check price, policy and signature counts with a separate literal C++17 search."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .data import DEFAULT, HERE, digest, rows, source, specifications
from .forest import require
from .values import analyze
from .proofs import opportunity


def build(exe):
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-pedantic",
            str(HERE / "literal.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def verify(exe, records, results):
    streams = [" ".join(str(c) for k in "xyz" for c in r["columns"][k]) for r in records]
    run = subprocess.run(
        [str(exe)], text=True, capture_output=True, input="\n".join(streams) + "\n", check=True
    )
    total = 0
    for expected, row, line in zip(results, records, run.stdout.splitlines(), strict=True):
        nums = list(map(int, line.split()))
        prices = expected["ceilings"]
        prefix = [expected["policies"], *(prices[k][0] for k in ("first", "second", "features"))]
        for r in (
            *expected["optimal"],
            *(prices[k] for k in ("common", "assisted", "joint", "reveal")),
        ):
            prefix.extend(r)
        for a, b in zip(*expected["forced"], strict=True):
            prefix.extend(a)
            prefix.extend(b)
        require(prefix == nums[: len(prefix)], "literal policy price", expected["id"])
        for alt in "yz":
            _, loss, mandatory = opportunity(row["columns"]["x"], row["columns"][alt])
            prefix.extend([mandatory, *(-1 if v is None else v for v in loss)])
        require(prefix == nums[: len(prefix)], "per-world sacrifice", expected["id"])
        after = nums[len(prefix) :]
        inventory = []
        for ix, freq in zip(after[::2], after[1::2], strict=True):
            a, r = divmod(ix, 33 * 9)
            b, d = divmod(r, 9)
            inventory.append((a, b, d, freq))
        require(
            expected["inventory"] == digest(inventory), "literal joint distribution", expected["id"]
        )
        total += nums[0]
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    source(args.root)
    total = 0
    with NamedTemporaryFile(prefix="probefork-", delete=False) as temporary:
        exe = Path(temporary.name)
    try:
        build(exe)
        for name in specifications():
            records, _, _ = rows(args.root, name)
            total += verify(exe, records, (analyze(r) for r in records))
    finally:
        exe.unlink(missing_ok=True)
    print(f"C++ enumeration matched all {total:,} shared decision trees.")


if __name__ == "__main__":
    main()
