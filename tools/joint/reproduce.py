"""Run a small pilot, rebuild all results, or independently audit an existing release."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .manifest import PROJECT, RELEASE, check, inspect


def invoke(module, *args, receive=None):
    cmd = [sys.executable, "-B", "-m", f"tools.joint.{module}", *map(str, args)]
    print("+", module, *args, flush=True)
    done = subprocess.run(
        cmd,
        cwd=PROJECT,
        check=True,
        stdout=None if receive is None else subprocess.PIPE,
    )
    if receive is not None:
        if receive.exists():
            check(
                receive.read_bytes() == done.stdout,
                f"replay receipt differs at {receive}",
            )
        else:
            receive.parent.mkdir(parents=True, exist_ok=True)
            with receive.open("xb") as f:
                f.write(done.stdout)


def core(folder, *, pilot, fit):
    extra = ("--pilot",) if pilot else ()
    if fit:
        invoke("train", folder / "training", *extra)
    invoke(
        "referee", folder / "training", *extra, receive=folder / "training-check.txt"
    )
    invoke("signals", folder, *extra)
    invoke("certify", folder, *extra)
    if fit:
        invoke("evaluate", folder, *extra)
    invoke("replay", folder, *extra, receive=folder / "replay.jsonl")
    if not pilot:
        invoke("tables", folder)
    if fit:
        invoke("sensitivity", folder, *extra)
    invoke("sensitivity_check", folder, *extra)
    if fit:
        invoke("sensitivity_eval", "evaluate", folder, *extra)
    invoke(
        "sensitivity_eval",
        "replay",
        folder,
        *extra,
        receive=folder / "sensitivity/replay.jsonl",
    )
    invoke("sensitivity_eval", "tables", folder, *extra)
    if pilot:
        print(inspect(folder, pilot=True), flush=True)


def full(folder, *, fit, verilog):
    if fit:
        invoke("basis_train", folder)
    invoke("basis_eval", "training", folder)
    invoke("gradients", folder)
    if fit:
        invoke("basis_eval", "evaluate", folder)
    invoke("basis_eval", "replay", folder, receive=folder / "basis/replay.jsonl")
    invoke("basis_eval", "tables", folder)
    invoke("greedy", folder)
    invoke("rank", folder)
    invoke("incentives", folder)
    extra = ("--verilog",) if verilog else ()
    invoke("incentives", folder, "--examples", *extra)
    invoke("penalties", folder, *extra)
    invoke("paired", folder, *extra)
    invoke("profiles", folder, *extra)
    invoke("on_device", folder)
    invoke("manifest", *(("--data", folder) if folder != RELEASE else ()))


def main():
    local = PROJECT / "work/joint-local"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "study", "audit"))
    parser.add_argument(
        "--folder", type=Path, help="study root, always containing the pilot/ subfolder"
    )
    parser.add_argument(
        "--verilog", action="store_true", help="also use Icarus in an existing audit"
    )
    args = parser.parse_args()
    fit = args.stage != "audit"
    verilog = args.stage == "study" or args.verilog
    if verilog and (not shutil.which("iverilog") or not shutil.which("vvp")):
        parser.error("the Verilog replays require iverilog and vvp on PATH")
    folder = (args.folder or (local if fit else RELEASE)).resolve()
    if fit:
        check(
            not folder.is_relative_to(RELEASE), "use a separate directory for training"
        )
    else:
        invoke("manifest", *(("--data", folder) if folder != RELEASE else ()))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = "1"
    core(folder / "pilot", pilot=True, fit=fit)
    if args.stage != "pilot":
        core(folder, pilot=False, fit=fit)
        full(folder, fit=fit, verilog=verilog)


if __name__ == "__main__":
    main()
