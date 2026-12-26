"""Cross-check the histograms with the alternative six-test search."""

from pathlib import Path
from os import environ
import subprocess
from tempfile import NamedTemporaryFile
from tools.sixlast.__main__ import inputs
import json


def run():
    saved = json.loads(Path("tools/bindingcheck/verified.json").read_text())["width"]
    here = Path(__file__).resolve().parent
    scratch = here.parents[1] / "work" / "native"
    scratch.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=scratch, suffix=".exe", delete=False) as tmp:
        exe = Path(tmp.name)
    try:
        subprocess.run(
            [
                environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                str(here / "cross_width.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        data = subprocess.check_output([str(exe)], input=inputs().encode())
    finally:
        exe.unlink(missing_ok=True)
    if data.split() != (here / "cross-width.txt").read_bytes().split():
        raise ValueError("independent count mismatch")
    observed = [list(map(int, line.split())) for line in data.decode().splitlines()]
    assert len(observed) == 4
    assert observed[0] == [saved["covered"], saved["profiles"], saved["aligned"]]
    tags = [
        "initial",
        "marginal",
        "joint_containing_e",
        "joint_triples",
        "joint_affordable",
        "marginal_triples_and_quartets",
        "joint_all",
        "below24",
        "at24",
        "above24",
    ]
    for name, arr in zip(("forced", "unequal", "disjoint"), observed[1:], strict=True):
        exact = dict(zip(tags, arr, strict=True))
        assert saved[name] == exact, (name, exact)
        print(name, exact)
    print(
        "Every published histogram count matched via sixlast plus competitor-difference signatures."
    )


if __name__ == "__main__":
    run()
