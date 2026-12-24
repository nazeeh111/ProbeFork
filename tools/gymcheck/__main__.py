"""Verify the exercise evidence, hostile inputs and Gymnasium behavior from a checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new scratch directory")
    parser.add_argument("--refit", action="store_true", help="repeat all seven PPO optimizations")
    args = parser.parse_args()
    if not __debug__:
        parser.error("the audit requires assertions")
    if HERE.parents[1] != Path.cwd().resolve():
        parser.error("run this command from the root of the full repository")
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    python = [sys.executable, "-B", "-u", "-m"]
    base = Path("results/pooled-ppo")
    with (dest / "check_pooled_ppo.json").open("x") as report:
        folders = [str(p) for p in sorted(base.glob("*-*")) if p.is_dir()]
        subprocess.run([*python, "tools.check_pooled_ppo", *folders], stdout=report, check=True)
    checks = ["records", "probes", "pooled_api", "one_error_gym", "native_classes", "recheck"]
    if args.refit:
        checks.extend(["retrain", "compare_fits"])
    for name in checks:
        print("Checking", name, flush=True)
        subprocess.run([*python, "tools.gymcheck." + name, str(dest)], check=True)
    for expected in sorted((HERE / "evidence").glob("*.json")):
        if expected.name == "archive-comparison.json":
            # The comparison itself enforces numerical identity. Compression
            # and other container metadata may differ on another host.
            continue
        observed = dest / expected.name
        if json.loads(observed.read_bytes()) != json.loads(expected.read_bytes()):
            raise ValueError(f"replay changed {expected.name}")
    print("All requested environment checks passed.")


if __name__ == "__main__":
    main()
