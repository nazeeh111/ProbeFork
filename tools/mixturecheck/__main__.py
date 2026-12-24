"""Independent executable checks of the threshold benchmark.

With no --only option, run all sections except the optional Gym interface.
--print writes fresh JSON to stdout. Otherwise compare against verified.json.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from . import check, conditional, interfaces, negative, planner, policy, ranks
from .policy import MODES

SECTIONS = {
    "policies": policy.run,
    "small": conditional.small,
    "residual": conditional.residual,
    "ranks": ranks.run,
    "negative": negative.run,
    "optics": interfaces.optics,
    "cli": interfaces.cli,
    "large-distance": lambda: planner.large("distance"),
    "large-union": lambda: planner.large("union"),
}


def run(name):
    if name == "gym":
        from . import gym

        return gym.run()
    return SECTIONS[name]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=[*SECTIONS, "gym"], action="append")
    parser.add_argument("--print", action="store_true")
    options = parser.parse_args()
    baseline = None
    if not options.print:
        baseline = json.loads(Path(__file__).with_name("verified.json").read_text(encoding="utf-8"))
    output = {}
    for name in options.only or SECTIONS:
        result = run(name)
        output[name] = result
        if baseline is not None:
            check(baseline[name] == result, "stale recorded evidence", name)
            print(name, "passed", flush=True)
        gc.collect()
    if "policies" in output:
        for rule in ("distance", "union"):
            if f"large-{rule}" in output:
                free = output[f"large-{rule}"]
                fixed = output["policies"][rule]["prefix"]
                for mode in MODES:
                    check(
                        free[mode][0] == fixed[mode][0] and free[mode][1] <= fixed[mode][1],
                        "prefix comparison",
                        rule,
                        mode,
                    )
    if options.print:
        print(json.dumps(output, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
