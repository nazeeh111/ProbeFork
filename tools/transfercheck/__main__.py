"""Independent audit of the six-test transfer and seven-test diagnostic.

Run from the checkout. The default verifies all histories, decisions, costs
and tables from the frozen tasks and released logits. Add --weights for
bit-exact CPU reconstruction and --parity to compare smaller devices against
the original native trainer. The --inputs diagnostic checks the population,
features and control values alone.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from hashlib import sha256
from math import factorial
from pathlib import Path

import numpy as np

from . import NAMES, NEW, PINS, POPULATION, RESULTS, SEEDS, check_inputs, digest, require
from .estimates import contributions, information, seed_draws, summarize
from .features import rebuild
from .inputs import seven, six
from .models import scores, verify
from .parity import parity
from .replay import replay


def log(message):
    print(message, file=sys.stderr, flush=True)


def evidence(g):
    """Record every example where sorting alone erases a difference between full menus."""
    only_after_sorting = []
    for i, p in enumerate(g.pairs):
        a, b = g.ids[0, 2 * i : 2 * i + 2].tolist()
        if a != b and sorted(a) == sorted(b):
            only_after_sorting.append(
                {
                    "record_within_size": i + 1,
                    "weight": p.weight,
                    "feature_ids": [a, b],
                    "opening_counts": p.q,
                }
            )
    return {
        "arms": g.roots,
        "orders": factorial(g.m),
        "fixed_batches_per_pair": 1 << g.m,
        "histories": len(g.index),
        "active_histories": int((g.stop < 0).sum()),
        "legal_state_actions": int((g.balance > 0).sum()),
        "full_equal_only_after_sorting": only_after_sorting,
    }


def audit(folder, strict, inputs=False, weights=False, native=False):
    check_inputs()
    inventory = {"population.tsv": digest(folder / "population.tsv")}
    require(inventory["population.tsv"] == POPULATION, "unexpected population.tsv")
    systems = {"six": six(folder / "population.tsv"), "seven": seven()}
    check = {
        "scope": "inputs only" if inputs else "policy replay and tables",
        "design": PINS,
        "artifacts": inventory,
        "checker": {
            p.name: digest(p)
            for p in Path(__file__).parent.glob("*.py")
            if not p.name.startswith("test_")
        },
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "banks": {},
        "tasks": {},
    }
    if native:
        check["native"] = parity(*systems.values())
        log("Compared all candidate inputs on truncated devices with the native encoder")
    studies = {}
    for group, records in systems.items():
        graphs, bank = rebuild(records)
        check["banks"][group] = {"vectors": len(bank), "sha256": sha256(bank.tobytes()).hexdigest()}
        for n, g in graphs.items():
            check["tasks"][n] = evidence(g)
        log(f"Derived {len(bank)} inputs for {group} tests")
        y = None
        if not inputs:
            key = f"{group}/logits.npz"
            inventory[key] = digest(folder / key)
            y = scores(folder / key, bank)
        studies[group] = graphs, bank, y
    if weights:
        require(not inputs, "--inputs cannot validate model weights")
        check["cpu"] = verify([(x, y) for _, x, y in studies.values()], strict)
        log("Regenerated every score from the original weights and initializations")
    info, individuals, means = {}, {}, {}
    for group, (graphs, _, y) in studies.items():
        scopes = {str(n): [g] for n, g in graphs.items()}
        if group == "six":
            scopes["six"] = list(graphs.values())
        for label, selected in scopes.items():
            info[label] = information(selected)
        if inputs:
            continue
        rates = {}
        for n, g in graphs.items():
            key = f"{group}/rows{n}.npz"
            inventory[key] = digest(folder / key)
            observed, tie_count = replay(folder / key, g, y)
            rates[n] = contributions(g, observed)
            count = len(NAMES) * g.roots * factorial(g.m)
            check["tasks"][n].update(
                policy_arm_orders=count,
                row_executions=2 * count * n,
                policy_states_with_ties=tie_count,
            )
            del observed
            log(f"Checked {count:,} policy, arm and order combinations at n={n}")
        for label, selected in scopes.items():
            individuals[label], means[label] = summarize(
                info[label], [rates[g.n] for g in selected]
            )
    check["controls"] = {
        label: {k: str(v) if not isinstance(v, int) else v for k, v in record.items()}
        for label, record in info.items()
    }
    if not inputs:
        from .tables import compare

        weight_digest = check.get("cpu", {}).get("weight_list_sha256")
        check["tables"] = compare(folder, inventory, info, individuals, means, weight_digest)
        check["bootstrap"] = {
            "optimization_seeds": [SEEDS, NEW],
            "rng_seed": 398729,
            "draws_per_study": len(seed_draws()[0]),
            "level": 0.95,
            "draws_sha256": [
                sha256(x.astype("<i8", copy=False).tobytes()).hexdigest() for x in seed_draws()
            ],
        }
    return check


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, default=RESULTS / "namedsix", nargs="?")
    parser.add_argument(
        "--strict", type=Path, default=RESULTS / "strict", help="five-test study folder"
    )
    parser.add_argument(
        "--parity", action="store_true", help="also build and compare the native encoder"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--inputs", action="store_true", help="check supplied tasks and controls only"
    )
    modes.add_argument(
        "--weights", action="store_true", help="also reconstruct every deployed CPU score"
    )
    args = parser.parse_args()
    try:
        data = audit(args.folder, args.strict, args.inputs, args.weights, args.parity)
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, IndexError, OSError, RuntimeError, ImportError) as exc:
        sys.exit(f"Transfer audit failed: {exc}")


if __name__ == "__main__":
    main()
