"""Check and optionally rerun the additional filters of the six-test census."""

import os
from pathlib import Path
import subprocess
import tempfile

from . import require

HERE = Path(__file__).resolve().parent
SPECTRUM = HERE.parent / "sixcheck" / "spectrum.txt"
RECORD = HERE / "width.txt"
FIELDS = ("initial", "marginal", "joint_containing_e", "joint_triples", "joint_affordable",
          "marginal_triples_and_quartets", "joint_all", "below24", "at24", "above24")


def read(text):
    baseline = {}
    for row in SPECTRUM.read_text(encoding="ascii").splitlines():
        key, code, *values = row.split()
        if key == "P":
            baseline[code] = list(map(int, values))
    require(len(baseline) == 21, "singleton patterns")
    rows = text.splitlines()
    require(len(rows) == len(baseline), "width receipt length")
    total = [0]*34
    for line, (key, header) in zip(rows, baseline.items(), strict=True):
        code, *data = line.split()
        require(code == key and len(data) == 34, "width columns")
        numbers = list(map(int, data))
        require(numbers[:4] == header, "width coverage")
        require(all(n >= 0 for n in numbers), "negative placement count")
        for pos in (4, 14, 24):
            x, y, e, t, h, q, z, low, mid, high = numbers[pos:pos+10]
            require(header[-1] >= x >= y >= e >= t >= h >= z and y >= q >= z,
                    "filters out of order")
            require(y == low + mid + high, "size subtotals")
        total = [s+n for s, n in zip(total, numbers, strict=True)]
    require(total[:4] == [767557632, 152081244, 68837896, 9080183], "wrong coverage")
    require(total[4::10] == [220456, 32696, 1608], "different six-test result")
    require(total[15] == 872 and total[25] == 24, "triple filter")
    require(total[19:21] == total[29:31] == [0, 0], "surviving full sets")
    return dict(patterns=len(rows), covered=total[0], visited=total[1], profiles=total[2],
                aligned=total[3], **{
                    name: dict(zip(FIELDS, total[p:p+10], strict=True))
                    for name, p in (("forced", 4), ("unequal", 14), ("disjoint", 24))
                })


def compare(scratch):
    from tools.sixcheck.patterns import candidates

    _, patterns = candidates()
    scratch.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix="width-", dir=scratch)
    os.close(fd)
    exe = Path(path).resolve()
    try:
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-Wall",
                        "-Wextra", "-Werror", HERE / "width.cpp", "-o", exe], check=True)
        exact = subprocess.run([exe], input="\n".join(patterns)+"\n", stdout=subprocess.PIPE,
                               text=True, check=True).stdout
    finally:
        exe.unlink(missing_ok=True)
    require(exact == RECORD.read_text(encoding="ascii"), "six-test recount mismatch")
    return read(exact)


def check():
    text = RECORD.read_text(encoding="ascii")
    out = read(text)
    try:
        read("\n".join(text.splitlines()[:-1]))
    except ValueError as failure:
        require(failure.args[0] == "width receipt length", "unexpected width failure")
    else:
        raise ValueError("accepted incomplete census")
    return out
