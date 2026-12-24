"""Independent full retention replay against the archived decisions and tables.

    python -B -m tools.keepcheck --published
    python -B -m tools.keepcheck.scores work/new-keep-scores
    python -B -m tools.keepcheck work/new-keep-scores

Use --export DIR for separate copies of the full audit and exploratory
interaction records. This command does not modify the release.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

from .conflicts import Conflicts
from .replay import HERE, K, N, NEW, OLD, compile_search, input_digests, panel
from .scores import (
    COHORTS,
    NEURAL,
    catalog,
    collect_inputs,
    digest,
    inventory,
    load_chunk,
    require,
    signature,
)
from .tables import DIR, FIELDS, compare, quantities, summarize


def freeze():
    return {
        "prediction_inputs": signature(collect_inputs()),
        "path_inputs": signature(input_digests()),
        "tables": {k: digest(DIR / (k + ".csv")) for k in FIELDS},
    }


def decision_map(directory, fingerprint):
    """Bind every score row to the public graph, including unused alternatives."""
    expected = {entry[-1] for entry in inventory()}
    if directory is None:
        with np.load(HERE / "decisions.npz", allow_pickle=False) as f:
            require(
                sorted(f.files) == sorted(["source", *[x[:-4] for x in expected]]),
                "unexpected published decisions",
            )
            require(f["source"].item() == fingerprint, "published score input drift")
            return {x[:-4]: f[x[:-4]] for x in sorted(expected)}
    have = {p.name for p in directory.glob("*.npz")}
    require(
        have == expected and not list(directory.glob("*.partial")), "expected complete score cache"
    )
    catalogs = {c: catalog(c) for c in COHORTS}
    actions = {}
    for cohort, h, arm, offset, name in inventory():
        cols = [r["columns"][arm] for r in catalogs[cohort][offset : offset + 64]]
        _, x = load_chunk(directory / name, fingerprint, cols, h)
        actions[name[:-4]] = x
    return actions


def audit(cache):
    sources = freeze()
    fingerprint = sources["prediction_inputs"]
    actions = decision_map(cache, fingerprint)
    decision_digest = signature({k: sha256(x.tobytes()).hexdigest() for k, x in actions.items()})
    tables = {key: {} for key in FIELDS}
    records = []
    conflicts = Conflicts()
    with TemporaryDirectory(prefix="scratch-", dir=cache, ignore_cleanup_errors=True) as folder:
        exe = Path(folder) / "enumerate"
        compile_search(exe)
        for cohort, (n, m) in COHORTS.items():
            aggregate = []
            cases = catalog(cohort)
            for b in (3, 4):
                for arm in ("left", "right"):
                    score, turns, count, pieces = panel(exe, actions, fingerprint, cohort, b, arm)
                    aggregate.append(quantities(score, turns))
                    overlap = cohort != "repoptics"
                    issued = 0
                    total_count = 0
                    complete_cost = 0
                    for start, solution, sets in pieces:
                        for owner, masks in enumerate(sets):
                            row = cases[start + owner]
                            conflicts.add(
                                cohort,
                                b,
                                arm,
                                row["id"],
                                row["columns"][arm],
                                masks,
                                solution,
                                owner,
                            )
                        issued += int(np.count_nonzero(solution["traces"][OLD:] >= 0))
                        total_count += int(solution["q"][:, 0].sum())
                        complete_cost += int(solution["cost"][:, 0].sum())
                    records.append(
                        dict(
                            cohort=cohort,
                            budget=b,
                            arm=arm,
                            menus=n,
                            width=m,
                            nodes=count.tolist(),
                            neural_choices=int(count.sum() * len(NEURAL)),
                            menus_by_incumbent=n * K,
                            retained_paths=n * N * K * len(NEW),
                            recorded_retention_purchases=issued,
                            prior_lookahead_paths=n * N * OLD,
                            matched_main_paths=n * N * K if overlap else 0,
                            exact_solve_count=total_count,
                            minimum_total_cost=complete_cost,
                            cross_checked_case_prices=n * N if overlap else 0,
                        )
                    )
                    print(f"Verified {cohort} {b} {arm}", file=sys.stderr, flush=True)
            # Only average after collecting both arms at both budgets.
            summarize(cohort, aggregate, tables)
    receipt = {
        "inputs": sources,
        "complete_decision_map": decision_digest,
        "archives": records,
        "totals": {
            name: sum(item[name] for item in records)
            for name in records[0].keys() - {"cohort", "budget", "arm", "width", "nodes"}
        },
        "tables": compare(tables),
    }
    require(sources == freeze(), "inputs changed mid-run")
    return receipt, conflicts.record(), actions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", nargs="?", type=Path, help="a completed independent score directory"
    )
    p.add_argument(
        "--published",
        action="store_true",
        help="use the included neural actions without recomputing their logits",
    )
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.published == (args.directory is not None):
        p.error("choose either a fresh score directory or --published")
    receipt, conflicts, actions = audit(args.directory)
    data = {"receipt.json": receipt, "conflicts.json": conflicts}
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            args.export / "decisions.npz",
            source=np.array(receipt["inputs"]["prediction_inputs"]),
            **actions,
        )
        for k, item in data.items():
            (args.export / k).write_text(
                json.dumps(item, indent=2, sort_keys=True) + "\n", encoding="utf8"
            )
    else:
        for k, item in data.items():
            target = json.loads((HERE / k).read_text())
            if k == "receipt.json":
                # Different floating-point libraries may differ by an ulp.
                # The original CSV comparison is already tolerance checked.
                item = {**item, "tables": dict(item["tables"])}
                for obj in (target, item):
                    error = obj["tables"].pop("largest_absolute_error")
                    require(0 <= error <= 2e-14, "recorded error outside tolerance")
            require(target == item, f"full verification disagrees with {k}")
    print(
        json.dumps(
            {"tables": receipt["tables"], "totals": receipt["totals"]}, indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
