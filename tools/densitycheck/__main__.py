"""Recompute finite checks for paper/dense.tex and paper/mixture.tex."""

import argparse
import json
from pathlib import Path

from .address import inspect_address
from .explicit import inspect_explicit
from .labels import inspect_labels
from .local import inspect_local
from .mixture import inspect_mixture
from .population import inspect_population

CHECKS = {
    "address": inspect_address,
    "explicit": inspect_explicit,
    "labels": inspect_labels,
    "local": inspect_local,
    "mixture": inspect_mixture,
    "population": inspect_population,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=CHECKS, help="run a single section")
    parser.add_argument(
        "--print", action="store_true", help="emit recomputed JSON instead of comparing"
    )
    args = parser.parse_args()
    selected = [args.only] if args.only else list(CHECKS)
    actual = {name: CHECKS[name]() for name in selected}
    if args.print:
        print(json.dumps(actual, indent=2, sort_keys=True))
        return
    expected = json.loads(Path(__file__).with_name("checks.json").read_text(encoding="utf-8"))
    if args.only is None and expected.keys() != actual.keys():
        raise SystemExit("Section names differ from checks.json.")
    for name in selected:
        if actual[name] != expected.get(name):
            raise SystemExit(f"Mismatch in {name}. Inspect with --only {name} --print.")
    print(f"Verified {', '.join(selected)} against checks.json.")


if __name__ == "__main__":
    main()
