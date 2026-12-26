"""Replay finite calculations and compare them with the archived outputs."""

import argparse
import difflib
import importlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import mkstemp

ROOT = Path(__file__).resolve().parent
SECTIONS = ("frontier", "projection", "four", "named", "prefix", "degree4")


def run_cube():
    """Compile the independent enumeration to a temporary executable."""
    descriptor, executable = mkstemp(prefix="weightedregion-")
    os.close(descriptor)
    try:
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-pedantic",
                str(ROOT / "cube.cpp"),
                "-o",
                executable,
            ],
            check=True,
        )
        return subprocess.run([executable], stdout=subprocess.PIPE, text=True, check=True).stdout
    finally:
        Path(executable).unlink(missing_ok=True)


def replay(name):
    if name == "cube":
        return run_cube()
    module = importlib.import_module(f".{name}", __package__)
    return json.dumps(module.main(), indent=2, sort_keys=(name == "degree4")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--only", choices=(*SECTIONS, "cube"), nargs="+", help="run just these named checks"
    )
    select.add_argument("--cpp", action="store_true", help="also run the C++17 implementation")
    parser.add_argument(
        "--print", action="store_true", help="print the verified output of a single check"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions. Remove -O and PYTHONOPTIMIZE.")
    names = args.only or ((*SECTIONS, "cube") if args.cpp else SECTIONS)
    if args.print and len(names) != 1:
        parser.error("--print needs exactly one --only selection")
    for name in names:
        path = ROOT / "receipts" / (name + (".txt" if name == "cube" else ".json"))
        expected = path.read_text()
        actual = replay(name)
        if actual != expected:
            diff = "".join(
                difflib.unified_diff(
                    expected.splitlines(True),
                    actual.splitlines(True),
                    fromfile=path.name,
                    tofile="replay",
                )
            )
            raise SystemExit(diff)
        if args.print:
            print(actual, end="")
        else:
            print(f"{name} verified", flush=True)


if __name__ == "__main__":
    main()
