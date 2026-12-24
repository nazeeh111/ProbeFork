"""Build the audit and compare the full deterministic output with the recorded evidence."""

import argparse
from difflib import unified_diff
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryFile, mkstemp

from tools.highstarts.construction import rows


HERE = Path(__file__).resolve().parent


def run():
    fd, exe = mkstemp(dir=HERE, prefix=".audit-")
    os.close(fd)
    try:
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            [*compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", HERE / "audit.cpp", "-o", exe],
            check=True,
            env={**os.environ, "TMPDIR": str(HERE)},
        )
        # Before the real input, flip B on the first row and check why it fails.
        bad = subprocess.run([exe], input="64 0\n", text=True, capture_output=True)
        if bad.returncode != 1 or bad.stderr.strip() != "row differs from construction":
            raise RuntimeError("the audit failed its changed-input control")

        # The solver scans the tables independently. Passing every emitted pair
        # also tests the public generator, including its alignment of row names.
        with TemporaryFile(dir=HERE, mode="w+", encoding="ascii") as data:
            for k in (*range(3, 12), 3, 9, 10, 11, 18):
                for a, b in rows(k):
                    data.write(f"{a} {b}\n")
            data.seek(0)
            return subprocess.run(
                [exe], stdin=data, text=True, stdout=subprocess.PIPE, check=True
            ).stdout
    finally:
        Path(exe).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", dest="emit", action="store_true", help="emit fresh counts")
    args = parser.parse_args()
    actual = run()
    if args.emit:
        sys.stdout.write(actual)
        return
    expected = (HERE / "evidence.txt").read_text(encoding="ascii")
    if actual != expected:
        sys.stderr.writelines(
            unified_diff(
                expected.splitlines(True), actual.splitlines(True), "evidence.txt", "recomputed"
            )
        )
        raise SystemExit("higher-order evidence mismatch")
    sys.stdout.write(actual)
    print("All counts matched. The altered input was rejected.")


if __name__ == "__main__":
    main()
