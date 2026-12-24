"""Recompute all training, deployment and comparison evidence for the strict study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools import check_census as census

from . import deploy, population, refit, tables
from .population import CENSUS, FOLDER, ROOT, SOURCES, digest, require


def pins(folder):
    """The per-fit records bind draws, optimization histories and checkpoints separately."""
    experiments = ROOT / "experiments"
    here = Path(__file__).resolve().parent
    return {
        "checker": {
            key: digest(here / key)
            for key in ("__init__.py", "__main__.py", "deploy.py", "tables.py")
        },
        "producers": {
            key: digest(experiments / key)
            for key in (
                *SOURCES,
                "strict/evaluate.py",
                "strict/analyze.py",
                "census.py",
                "census.cpp",
            )
        },
        "census": {
            key: digest(CENSUS / key)
            for key in ("logits.npz", "population.tsv", *(f"rows{n}.npz" for n in census.SIZES))
        },
        "deployment": {
            key: digest(folder / "deploy" / key)
            for key in ("logits.npz", *(f"rows{n}.npz" for n in census.SIZES))
        },
        "tables": {
            key: digest(folder / "tables" / key)
            for key in (
                "population.json",
                "training.csv",
                "information.csv",
                "per_seed.csv",
                "policies.csv",
                "contrasts.csv",
            )
        },
    }


def check_deployment(folder, samples):
    keys, logits = deploy.score_bank(folder)
    seen, raw, layers = {}, {}, []
    for n in census.SIZES:
        data = deploy.graph(folder, n, samples)
        levels = census.inspect_graph(n, data, keys, logits, seen)
        costs = deploy.replay(levels, data)
        raw[n] = deploy.rates(n, data, costs)
        layers.append(
            {
                "rows": n,
                "pairs": len(data["support"]),
                "graph_nodes": len(data["nodes"]),
                "informative_actions": int((data["nodes"][:, 1::3] > 0).sum()),
                "arm_policy_orders": data["events"].size // 4,
            }
        )
        print(
            f"Verified every policy, priority and branch at size {n}", file=sys.stderr, flush=True
        )
        del data, levels, costs
    require(set(seen) == set(keys), "unused numerical features")
    result = {
        "unique_features": len(seen),
        "checked_logits": logits.size,
        "base_rules": len(deploy.NAMES),
        "priorities": len(census.ORDERS),
        "layers": layers,
        "arm_policy_orders": sum(x["arm_policy_orders"] for x in layers),
        "row_policy_orders": sum(x["arm_policy_orders"] * x["rows"] for x in layers),
    }
    return raw, result


def verify(folder, cache=None):
    initial = pins(folder)
    samples = population.inputs()
    enumeration = census.check_population(samples)
    matching = population.audit(folder)
    tables.check_population(folder / "tables/population.json", matching)
    fits = refit.replay(folder, cache=cache)
    counts = tables.training(folder, fits)
    raw, deployment = check_deployment(folder, samples)
    analysis = tables.verify(folder, samples, raw)
    require(initial == pins(folder), "deployment files changed during verification")
    return {
        "inputs": initial,
        "enumeration": enumeration,
        "population": matching,
        "optimization": fits,
        "training": counts,
        "deployment": deployment,
        "tables": analysis,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    parser.add_argument(
        "--cache",
        type=Path,
        help="trust and resume only your own completed per-fit optimizer receipts",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.cache), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
