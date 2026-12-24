"""Reproduce the 64-seed partner-credit comparison with a separate implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools import check_census as census
from tools.strictcheck import population, tables
from tools.strictcheck.population import CENSUS, ROOT, digest, require

from . import deploy, fit, report
from .streams import FOLDER, MODES, SEEDS


def pins(folder):
    """The optimizer report separately covers the per-fit results and program versions."""
    here = Path(__file__).resolve().parent
    return {
        "checker": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (
                here / "__init__.py",
                here / "__main__.py",
                here / "deploy.py",
                here / "report.py",
                Path(tables.__file__).resolve(),
                ROOT / "tools/strictcheck/deploy.py",
            )
        },
        "producers": {
            name: digest(ROOT / "experiments" / name)
            for name in (
                "confirmation/analyze.py",
                "confirmation/evaluate.py",
                "strict/evaluate.py",
                "strict/analyze.py",
                "census.cpp",
                "census.py",
            )
        },
        "census": {
            name: digest(CENSUS / name)
            for name in ("logits.npz", *(f"rows{n}.npz" for n in census.SIZES))
        },
        "deployment": {
            name: digest(folder / "deploy" / name)
            for name in ("logits.npz", *(f"rows{n}.npz" for n in census.SIZES))
        },
        "tables": {
            name: digest(folder / "tables" / name)
            for name in (
                "information.csv",
                "training.csv",
                "per_seed.csv",
                "policies.csv",
                "contrasts.csv",
                "decision.json",
            )
        },
    }


def verify(folder=FOLDER, cache=None, *, pilot=False):
    before = pins(folder)
    prior = None if pilot else report.historical(folder, population.FOLDER)
    samples = population.inputs()
    enumeration = census.check_population(samples)
    seeds = (907,) if pilot else SEEDS
    fresh = fit.replay(folder, cache, seeds, MODES)
    totals = report.training(folder, fresh)
    raw, deployment = deploy.replay(folder, samples, pilot=pilot)
    result = report.verify(folder, samples, raw, pilot=pilot)
    require(before == pins(folder), "deployment records or scripts changed during replay")
    return {
        "inputs": before,
        "enumeration": enumeration,
        "preflight": prior,
        "pilot": pilot,
        "fits": fresh,
        "training": totals,
        "deployment": deployment,
        "tables": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    parser.add_argument("--pilot", action="store_true", help="separate seed-907 pipeline only")
    parser.add_argument("--cache", type=Path, help="resume only your own verified optimizer fits")
    args = parser.parse_args()
    result = verify(args.folder, args.cache, pilot=args.pilot)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
