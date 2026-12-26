"""Reconstruct optimal local messages and verify all released three-test reports."""

import argparse
import json
from pathlib import Path

from . import audit, controls, policy
from .extend import Filler
from .tables import HERE, ROOT, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=ROOT / "work/codereplay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--only", choices=tuple(audit.COHORTS))
    mode.add_argument(
        "--policy", action="store_true", help="one-bit and two-bit controller example"
    )
    mode.add_argument(
        "--controls", action="store_true", help="tiny supports and deliberate changes"
    )
    parser.add_argument(
        "--independent",
        action="store_true",
        help="do not read the original solver's results, skip corruption checks",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        dest="emit",
        help="print reconstruction instead of checking our receipt",
    )
    opts = parser.parse_args()
    output = {}
    with Filler(opts.scratch) as engine:
        if opts.policy or not (opts.only or opts.controls):
            data = policy.audit(engine)
            if not opts.emit:
                require(data == json.loads((HERE / "policy.json").read_bytes()), "group example")
                print("Checked all six settings and all 189 nonempty group values.", flush=True)
            else:
                output["group"] = data
        if not opts.policy:
            if not opts.only:
                output["literal"] = controls.literal(engine)
                if not opts.independent:
                    output["rejected"] = controls.tamper(engine)
            if not opts.controls:
                for cohort in (opts.only,) if opts.only else audit.COHORTS:
                    for r in (0, 1, 2):
                        key = f"{cohort}-{r}"
                        data, witness_count, detail = audit.audit(
                            cohort, r, engine, not opts.independent
                        )
                        if detail:
                            output["examples"] = detail
                        output[key] = data
                        if not opts.independent:
                            output[key]["obstructions"] = witness_count
                        if not opts.emit:
                            print(
                                key,
                                data["records"],
                                "records, mean joint bits",
                                data["mean_bits"]["joint"],
                                flush=True,
                            )
    if opts.emit:
        print(json.dumps(output, indent=2))
    elif output:
        observed = json.loads((HERE / "evidence.json").read_bytes())
        for key, row in output.items():
            if opts.independent:
                observed[key].pop("obstructions", None)
            require(row == observed[key], "receipt mismatch", key)
        print("All requested reconstruction checks passed.")


if __name__ == "__main__":
    main()
