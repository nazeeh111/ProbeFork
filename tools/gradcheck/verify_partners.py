"""Check the partner training replay, final policies and all transfer results.

Pass a local partner_fit directory to also check the optimizer replay.
Without one, verify the transfer results using the supplied checkpoints.
Inference follows the original CPU batching. The
independent context audit supplies an exact reader, classical trees, features,
network and resampler. No experiment or native module is imported.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tools import check_contexts as ref

from .exact import check
from .partner_fit import (
    LEDGER,
    RULES,
    STEPS,
    STUDY,
    cache_key,
    feature_lookup,
    inputs,
    records,
    refit,
)
from .probes import rejects

POPULATIONS = (
    ("optics", 3, 320),
    ("optics", 4, 320),
    ("stress-optics", 4, 80),
    ("stress-circuit", 3, 128),
)
REFERENCES = (*ref.BASELINES, *(f"random:{i}" for i in range(8)))
CONTRASTS = (
    ("cycle", "reciprocal"),
    ("average", "reciprocal"),
    ("average", "cycle"),
    *((method, "conventional") for method in RULES[1:]),
)


def refits(folder, cache, pairs, bank):
    weights = {}
    training = {}
    files = {}
    worst = defaultdict(float)
    for seed in ref.SEEDS:
        runs = {}
        for method in RULES:
            pin, log, raw, state = records(folder, seed, method, pairs, bank)
            key = f"{method}-{seed}"
            weights[f"{method}:{seed}"] = state
            doc = ref.decode((cache / (key + ".json")).read_bytes())
            check(doc["identity"] == cache_key(pin), "stale replay or changed source")
            detail = doc["result"]
            check(
                detail["exposure"] == log[-1]["exposure"]
                and detail["trace"] == log[-1]["trace"]
                and detail["first_norm"] == log[0]["norm"]
                and detail["steps"] == STEPS
                and detail["tests"] == np.count_nonzero(raw["tests"] >= 0)
                and detail["certified"] == raw["reward"].sum(),
                "replay summary differs",
            )
            runs[method] = detail
            files.update(pin)
            training[method, str(seed)] = {
                "steps": STEPS,
                "episodes": STEPS * 96,
                "tests": detail["tests"],
                "successes": detail["certified"],
                "cpu": log[-1]["cpu"],
                "wall": log[-1]["wall"],
                "trace": detail["trace"],
                "exposure": detail["exposure"],
                "weights": pin[key + ".safetensors"],
                "archive": pin[key + ".npz"],
            }
        check(len({r["exposure"] for r in runs.values()}) == 1, "unmatched design")
        check(len({r["trace"] for r in runs.values()}) == 4, "duplicated run")
        errors = runs["average"]["orbit"]
        check(set(errors) == {"cycle", "reciprocal"}, "missing exchange controls")
        for name, value in errors.items():
            check(0 <= value < 1e-5, "averaging identity fails")
            worst[name] = max(worst[name], value)
            for method in RULES:
                training[method, str(seed)]["error_" + name] = value
    ref.compare_csv(folder / "tables/training.csv", ("policy", "seed"), training)
    return weights, {
        "refits": len(training),
        "steps": len(training) * STEPS,
        "episodes": len(training) * STEPS * 96,
        "tests": sum(r["tests"] for r in training.values()),
        "successes": sum(r["successes"] for r in training.values()),
        "max_orbit_residual": dict(worst),
        "files": files,
    }


@torch.no_grad()
def decision_check(cols, evidence, state, features):
    """Predict a move per reachable public state and compare with its recorded move."""
    actor = ref.actor(0, {k: state[k] for k in ("gate", "base", "norm")})
    actor.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    actor.eval()
    ids = np.arange(len(cols))
    survivors = np.full(len(cols), 65535, np.uint32)
    h = evidence.shape[-1]
    count = 0
    for depth in range(h):
        yes = cols[ids] & survivors[:, None]
        legal = (yes > 0) & (yes < survivors[:, None])
        active = legal.any(axis=1)
        if not active.any():
            break
        ids, survivors, legal = ids[active], survivors[active], legal[active]
        # The context reader has already verified that *every* row in one
        # public state uses the same decision. Choose one representative.
        truth = np.floor(np.log2(survivors.astype(np.float64))).astype(np.int32)
        recorded = evidence[ids, truth, depth]
        for start in range(0, len(ids), 1024):
            part = slice(start, start + 1024)
            x = np.stack(
                [
                    features(int(i), int(s), h - depth)
                    for i, s in zip(ids[part], survivors[part], strict=True)
                ]
            )
            scores = ref.logits(actor, torch.from_numpy(x), legal[part])
            check(np.array_equal(scores.argmax(1).numpy(), recorded[part]), "wrong policy move")
        count += len(ids)
        positive = cols[ids, recorded] & survivors
        survivors = np.concatenate((positive, survivors - positive))
        ids = np.concatenate((ids, ids))
    return count


def verify_arm(path, rows, side, horizon, names, models, ledger):
    """Validate original controls and replay every new policy from its fitted tensors."""
    columns = ref.columns(rows, None, side)
    master = STUDY / "paths" / path.name
    check(ref.checksum(master) == ledger["archives"][path.name]["sha256"], "old reference drift")
    prior = ref.archive(master)
    data = ref.archive(path)
    check(set(prior) == set(data), "incomplete transfer archive")
    n = len(REFERENCES)
    for key in data:
        cut = slice(n) if key in ("names", "traces", "live") else slice(None)
        check(np.array_equal(prior[key][cut], data[key][cut]), "changed references in " + key)
    # The independent panel reader recomputes public masks, attainable
    # scores, classical and random policies, and checks non-anticipation.
    arm = ref.panel(path, rows, None, side, horizon, names, models, False)
    menus = [tuple(map(int, c)) for c in columns]

    @lru_cache(maxsize=65536)
    def features(index, live, left):
        return ref.features(menus[index], live, left)

    decisions = 0
    for position, key in enumerate(names[n:], n):
        decisions += decision_check(columns, data["traces"][position], models[key], features)
    features.cache_clear()
    return arm, decisions


def transfer(folder, models, ledger, seeds=ref.SEEDS):
    names = [*REFERENCES, *(f"{r}:{s}" for s in seeds for r in RULES)]
    check(set(names[len(REFERENCES) :]) == set(models), "unexpected checkpoints")
    panels = {}
    paths = {}
    episodes = decisions = 0
    for label, h, size in POPULATIONS:
        path = f"datasets/{label}.jsonl.gz"
        check(ref.checksum(STUDY / path) == ledger["inputs"][path], "wrong transfer systems")
        rows = list(ref.records(STUDY / path))
        check(len(rows) == len({r["id"] for r in rows}) == size, "wrong system identifiers")
        pair = []
        for side in ("left", "right"):
            file = folder / "paths" / f"{label}-{h}-{side}.npz"
            arm, nodes = verify_arm(file, rows, side, h, names, models, ledger)
            paths[file.name] = ref.checksum(file)
            decisions += nodes
            episodes += 16 * size * len(names)
            pair.append(arm)
            print(f"Verified {file.name}, {nodes} learned decisions", file=sys.stderr)
        twin, scores = ref.measure(*pair)
        if label.startswith("stress"):
            check(np.all(twin["disjoint"]), "unexpected common opening")
        panels[label, str(h)] = twin | scores | {"realized": scores["success"] - twin["common"]}
    panels["optics", "avg"] = {
        key: np.mean([value, panels["optics", "4"][key]], axis=0)
        for key, value in panels["optics", "3"].items()
    }
    result = tables(folder, names, panels)
    return {**result, "episodes": episodes, "decision_nodes": decisions, "paths": paths}


def tables(folder, names, panels):
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[name.partition(":")[0]].append(i)
    summaries, individual, differences = {}, {}, {}
    for (name, budget), scores in panels.items():
        for policy, indices in groups.items():
            key = name, budget, policy
            for index in indices:
                replicate = names[index].partition(":")[2]
                individual[*key, replicate] = {
                    "panel": "study",
                    **{k: float(m[index].mean()) for k, m in scores.items()},
                }
            line = {k: float(v[indices].mean()) for k, v in scores.items()}
            summaries[key] = {"panel": "study", **line, "per_test": line["success"] / line["tests"]}
        for field in ("success", "tests", "margin", "realized"):
            values = scores[field]
            for a, b in CONTRASTS:
                delta = values[groups[a]] - values[groups[b]]
                differences[name, budget, field, a, b] = ref.estimate([delta])
    root = folder / "tables"
    labels = ("cohort", "budget", "policy")
    ref.compare_csv(root / "policies.csv", labels, summaries)
    ref.compare_csv(root / "seedwise.csv", (*labels, "replicate"), individual)
    ref.compare_csv(root / "contrasts.csv", ("cohort", "budget", "metric", "a", "b"), differences)
    return {
        "contrasts": len(differences),
        "summaries": len(summaries),
        "seedwise_rows": len(individual),
        "crossed_replicates": 10000,
        "optics_success": {r: summaries["optics", "avg", r]["success"] for r in RULES},
        "optics_contrasts": {
            f"{a} - {b}": differences["optics", "avg", "success", a, b] for a, b in CONTRASTS
        },
    }


def negative_controls(folder, pairs, bank, weights):
    """Use wrong but attainable first steps and legal paths from another policy."""
    _, log, raw, actor = records(folder, 101, "cycle", pairs, bank)
    _, _, alternative, _ = records(folder, 101, "reciprocal", pairs, bank)
    lookup = feature_lookup(pairs)

    def check_fitting(replacement):
        refit(pairs, bank, lookup, 101, "cycle", log, raw | replacement, actor)

    gradient = rejects(
        lambda: check_fitting({"gradient": alternative["gradient"]}), "first clipped gradient"
    )
    # Exchange both left realizations while keeping their own rewards.
    # The paths are still legal for the same truth and setting, but the
    # assignment to the two independent Gumbel draws no longer agrees.
    altered = {k: raw[k].copy() for k in ("tests", "reward")}
    for values in altered.values():
        blocks = values[0].reshape(24, 4, *values.shape[2:])
        blocks[:, [0, 2]] = blocks[:, [2, 0]]
    trajectory = rejects(lambda: check_fitting(altered), "trajectory mismatch")
    data = ref.archive(folder / "paths/optics-3-left.npz")
    i = list(data["names"]).index("reciprocal:101")
    menus = [tuple(map(int, row)) for row in data["columns"]]

    def features(index, live, h):
        return ref.features(menus[index], live, h)

    # This legal policy was checked on the full panel. Assign its valid
    # path to the other checkpoint without touching the original archive.
    policy = rejects(
        lambda: decision_check(data["columns"], data["traces"][i], weights["cycle:101"], features),
        "wrong policy move",
    )
    return {"other_gradient": gradient, "same_menu_exchange": trajectory, "other_path": policy}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cache", type=Path, nargs="?", help="local outputs of tools.gradcheck.partner_fit"
    )
    p.add_argument("--folder", type=Path, default=STUDY / "partners")
    a = p.parse_args()
    ref.load_numeric(strict=True)
    pairs, bank, ledger = inputs()
    if a.cache is None:
        fitting = None
        weights = {
            f"{rule}:{seed}": records(a.folder, seed, rule, pairs, bank)[3]
            for seed in ref.SEEDS
            for rule in RULES
        }
    else:
        weights, fitting = refits(a.folder, a.cache, pairs, bank)
    results = transfer(a.folder, weights, ledger)
    print(
        json.dumps(
            {
                "ledger": LEDGER,
                "seeds": ref.SEEDS,
                "full_training_replay": a.cache is not None,
                "programs": {
                    path.name: ref.checksum(path)
                    for path in (
                        Path(__file__),
                        Path(__file__).with_name("partner_fit.py"),
                        Path(ref.__file__),
                    )
                },
                "training": fitting,
                "transfer": results,
                "rejected_controls": negative_controls(a.folder, pairs, bank, weights),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
