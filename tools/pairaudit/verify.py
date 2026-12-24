"""Verify all correspondence fits, deployment actions, references and tables.

Use a trusted cache from tools.pairaudit.fit. The input, reference and theorem
checks are also available as standalone, independent scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools import check_contexts as ref
from tools.gradcheck import verify_partners as prior

from . import bounds, cohorts, estimates, fit, score, theorem
from .cohorts import DESIGNS, FOLDER, check, raw

SIDES = ("left", "right")
REFS = (*ref.BASELINES, *(f"random:{i}" for i in range(8)))
NAMES = (*REFS, *(f"{mode}:{seed}" for seed in fit.SEEDS for mode in ("initial", *fit.MODES)))


def training(folder, cache):
    pairs, bank = fit.load_inputs()
    models = {}
    pins = {}
    rows = {}
    fixed = distinct = 0
    build = fit.version()
    for seed in fit.SEEDS:
        actor = ref.actor(seed, bank)
        models[f"initial:{seed}"] = {k: v.numpy() for k, v in actor.state_dict().items()}
        first = None
        for mode in fit.MODES:
            key = f"{mode}-{seed}"
            files, reports, data, state = fit.read_run(folder, mode, seed, pairs, bank)
            identity = {"name": key, **build, "inputs": files}
            rec = ref.decode((cache / (key + ".json")).read_bytes())
            check(rec["identity"] == identity, "stale fit " + key)
            summary = fit.summary(mode, seed, reports, data)
            check(rec["result"] == summary, "invalid fit summary " + key)
            rows[mode, str(seed)] = summary
            if first is None:
                first = data
                fixed += int((data["permutation"] == np.arange(16)).sum())
                distinct += sum(len(set(row)) for row in data["indices"])
            else:
                for k in ("indices", "permutation"):
                    check(np.array_equal(data[k], first[k]), "different schedule")
                for k in ("tests", "reward"):
                    check(np.array_equal(data[k][0], first[k][0]), "different first trajectory")
            models[f"{mode}:{seed}"] = state
            pins.update(files)
        check(len({rows[m, str(seed)]["exposure"] for m in fit.MODES}) == 1, "unmatched exposure")
    check(
        set(pins)
        == {
            x.name
            for x in (folder / "weights").iterdir()
            if x.suffix in (".npz", ".safetensors", ".jsonl")
        },
        "run inventory",
    )
    path = folder / "tables/training.csv"
    audited = estimates.compare(path, ("policy", "seed"), rows)
    return models, {
        **build,
        "training_table": audited,
        "files": pins,
        "steps": sum(x["steps"] for x in rows.values()),
        "episodes": sum(x["episodes"] for x in rows.values()),
        "purchases": sum(x["purchases"] for x in rows.values()),
        "successful_episodes": sum(x["verified"] for x in rows.values()),
        "joint_cases": sum(x["joint"] for x in rows.values()),
        "scheduled_system_draws_per_method": len(fit.SEEDS) * fit.STEPS * 3,
        "distinct_within_batch_per_method": distinct,
        "permuted_rows_per_method": len(fit.SEEDS) * fit.STEPS * 3 * 16,
        "fixed_points_per_method": fixed,
    }


def validate_classical(d, cols, horizon):
    """Rebuild all six classical trees and all eight random trees."""
    trials = [ref.controls(tuple(map(int, c)), horizon) for c in cols]
    for i, name in enumerate(("cell", "q", "cost", "fixed", "subset")):
        check(np.array_equal(d[name], [trial[i] for trial in trials]), "wrong " + name)
    check(
        np.array_equal(d["traces"][:6], np.stack([row[-1] for row in trials], axis=1)),
        "wrong classical action",
    )
    for j in range(8):
        expected = ref.greedy(cols, horizon, "random", None, j)
        check(np.array_equal(expected, d["traces"][j + 6]), "wrong random action")


def learned_actions(d, cols, models):
    menus = [tuple(map(int, c)) for c in cols]

    @lru_cache(maxsize=65536)
    def features(i, live, h):
        return ref.features(menus[i], live, h)

    count = 0
    for j, name in enumerate(NAMES[len(REFS) :], len(REFS)):
        count += prior.decision_check(cols, d["traces"][j], models[name], features)
    features.cache_clear()
    return count


def one_panel(folder, cohort, horizon, side, cols, models):
    path = folder / "paths" / f"{cohort}-{horizon}-{side}.npz"
    d = ref.archive(path)
    schema = {"q", "cost", "fixed", "subset", "cell", "names", "traces", "live", "columns"}
    check(set(d) == schema and d["names"].tolist() == list(NAMES), "panel roster or schema")
    check(
        d["columns"].dtype == np.uint32 and np.array_equal(d["columns"], cols),
        "wrong deployment population",
    )
    check(d["traces"].shape == (len(NAMES), len(cols), 16, horizon), "trajectory shape")
    # Reconstruct the full relation between every possible truth and
    # every other row still compatible with its observed transcript.
    certified, live = ref.replay(cols, d["traces"])
    check(np.array_equal(live, d["live"]), "survivor set mismatch")
    validate_classical(d, cols, horizon)
    decisions = learned_actions(d, cols, models)
    check(np.all(certified.sum(-1) <= d["q"][:, 0]), "above marginal ceiling")
    check(np.array_equal(certified[4].sum(-1), d["q"][:, 0]), "unattained marginal ceiling")
    print(f"Verified {path.name}: {decisions} learned decisions", file=sys.stderr, flush=True)
    record = {"sha256": raw(path), "episodes": int(certified.size), "neural_decisions": decisions}
    return certified, (d["traces"] >= 0).sum(-1), d["cell"], record


def transfer(folder, models, references):
    details, panels = {}, {}
    for cohort in DESIGNS:
        rows = cohorts.read_cohort(folder, cohort)
        cols = np.stack([ref.columns(rows, None, side) for side in SIDES], axis=1)
        for h in (3, 4):
            witness = folder / "reference" / f"{cohort}-{h}.npz"
            check(raw(witness) == references[cohort][str(h)]["archive"], "reference changed")
            certified = bounds.load(witness, cols, h)
            scores, costs, cells = [], [], []
            for s, side in enumerate(SIDES):
                solved, spent, cell, info = one_panel(folder, cohort, h, side, cols[:, s], models)
                details[f"{cohort}-{h}-{side}"] = info
                wins = certified["wins"][:, :, s].T
                target = (wins[..., None] & (1 << np.arange(16))) != 0
                shots = (certified["traces"][:, :, s] >= 0).sum(-1).transpose(1, 0, 2)
                scores.append(np.concatenate((solved, target)))
                costs.append(np.concatenate((spent, shots)))
                cells.append(cell)
            check(np.array_equal(*cells), "different refined truth classes")
            sizes = np.bitwise_count(cells[0])
            metrics = estimates.outcomes(*scores, *costs, sizes)
            check(np.all(metrics["both"] <= metrics["both"][-2]), "above joint bound")
            check(np.all(metrics["marginal"] <= metrics["marginal"][-1]), "above total bound")
            panels[cohort, h] = metrics
    result = estimates.audit(folder, [*NAMES, "joint_oracle", "marginal_joint"], panels)
    return {
        "evaluation_episodes": sum(x["episodes"] for x in details.values()),
        "learned_decisions": sum(x["neural_decisions"] for x in details.values()),
        "paths": details,
        **result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="trusted completed fit receipts")
    p.add_argument("--folder", type=Path, default=FOLDER)
    a = p.parse_args()
    models, runs = training(a.folder, a.cache)
    print("Verified all training receipts and exposures", file=sys.stderr)
    data = cohorts.audit(a.folder)
    refs = bounds.audit(a.folder)
    print("Checked fresh populations and centralized references", file=sys.stderr)
    results = transfer(a.folder, models, refs)
    programs = {
        Path(m.__file__).name: raw(Path(m.__file__))
        for m in (bounds, cohorts, estimates, fit, ref, prior, score, theorem)
    }
    programs[Path(__file__).name] = raw(Path(__file__))
    record = {
        "programs": programs,
        "tables": {f.name: raw(f) for f in sorted((a.folder / "tables").glob("*.csv"))},
        "theorem": theorem.verify(),
        "score_identity": score.check(),
        "cohorts": data,
        "references": refs,
        "refits": runs,
        "transfer": results,
    }
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
