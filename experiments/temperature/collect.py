"""Collect frozen-policy histories, run the supervised reader and lock calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from experiments.merge import load, write_npz
from .data import (CALIBRATION, COHORTS, HERE, POLICIES, PROTOCOL, ROOT, SEEDS, TEST,
                   load as catalog, plan, require, save_json, sha)
from .metrics import GRID, likelihood

ARM = ("left", "right")
STUDY = ROOT/"results"


def sources():
    """All model inputs are outputs of the earlier known-menu study."""
    files = [HERE/f for f in ("PROTOCOL.md", "cohorts.json", "data.py", "collect.py", "metrics.py")]
    files += [HERE.parent/f for f in ("evaluate.py", "native.py", "kernels.cpp", "train.py",
                                      "smol.py", "reader.py", "reader_eval.py", "catalog.py")]
    for seed in SEEDS:
        files.extend((STUDY/f"weights/smol-{seed}.safetensors",
                      STUDY/f"readers/reader-{seed}.json",
                      STUDY/f"readers/reader-{seed}.safetensors"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def models(seeds):
    from experiments import reader_eval, train
    for seed in seeds:
        actor, meta = train.restore(STUDY/f"weights/smol-{seed}.safetensors")
        require(meta["mode"] == "smol" and meta["seed"] == str(seed), "wrong selector", seed)
        reader, historical = reader_eval.restore(STUDY/"readers", seed)
        yield actor.eval(), reader, historical


def acquisitions(key, columns, budget, arm, policies, agents):
    from experiments import native
    from experiments.evaluate import learned
    for name in policies:
        if name == "smol":
            yield np.stack([learned(actor, "smol", 16, columns, budget) for actor, _, _ in agents])
        else:
            if name == "random":
                seed = 26130000 + 100*tuple(COHORTS).index(key) + 10*(budget-3) + arm
                paths = learned(None, None, 16, columns, budget, np.random.default_rng(seed))
            else:
                paths = native.actions(16, columns, budget, name)
            yield np.broadcast_to(paths, (len(agents), *paths.shape))


def collect(rows, key, agents, seeds=SEEDS, policies=POLICIES):
    from experiments import evaluate, reader
    from experiments.reader_eval import first_separator
    size = (len(policies), len(seeds), len(rows), 2, 2, 16)
    columns = np.asarray([[r["columns"][arm] for arm in ARM] for r in rows], np.uint32)
    data = dict(seeds=np.asarray(seeds), policies=np.asarray(policies), columns=columns,
                ids=np.asarray([r["id"] for r in rows]),
                cell=np.zeros((len(rows), 2, 16), dtype=np.uint32),
                live=np.empty(size, np.uint32), spent=np.empty(size, np.int8),
                proposal=np.empty(size, np.uint32), truth=np.empty(size, np.int8),
                logits=np.empty((*size, 3), np.float32), accepted=np.empty(size, bool),
                traces=np.full((*size, 4), -1, dtype=np.int8),
                separator=np.empty(size, np.int8))
    require(len(agents) == len(seeds), "actor count")
    start = process_time()
    for b, budget in enumerate((3, 4)):
        for arm in range(2):
            cols = columns[:, arm].copy()
            for p, trials in enumerate(acquisitions(key, cols, budget, arm, policies, agents)):
                for i, (_, model, _) in enumerate(agents):
                    action = trials[i]
                    live, cell, cost = evaluate.replay(16, cols, action)
                    require(np.all((cost == budget) | (live == cell)), "early stop")
                    if p == i == b == 0:
                        data["cell"][:, arm] = cell
                    require(np.array_equal(cell, data["cell"][:, arm]), "inconsistent class")
                    truth = np.where(live != cell, 2, np.where(np.bitwise_count(live) == 1, 0, 1))
                    members, z = reader.assess(model, cols, action)
                    require(z.dtype == np.float32 and np.isfinite(z).all(), "invalid reader output")
                    verdict = z.argmax(-1)
                    separator = np.where(verdict == 2, first_separator(cols, members[None])[0], -1)
                    accepted = (verdict == truth) & (members == live)
                    require(np.all(~accepted | (verdict != 2) | (separator >= 0)), "missing witness")
                    ix = (p, i, slice(None), b, arm)
                    data["traces"][ix][..., :budget] = action
                    for field, values in (("live", live), ("spent", cost), ("proposal", members),
                                          ("truth", truth), ("logits", z), ("accepted", accepted),
                                          ("separator", separator)):
                        data[field][ix] = values
                print(key, budget, ARM[arm], policies[p], "through", round(process_time()-start, 3),
                      "CPU seconds", flush=True)
    return data


def write(path, check, **data):
    require(not check or path.is_file(), "missing record", path)
    write_npz(path, **data)


def verify_lock(folder):
    plan()
    entry = json.loads((folder/"scales.json").read_bytes())
    require(entry["protocol"] == PROTOCOL and entry["inputs"] == sources(), "source drift")
    for filename, digest in entry["files"].items():
        require(sha(folder/filename) == digest, "different inputs", filename)
    fit = load(folder/"fitting.npz")
    require(np.array_equal(fit["grid"], GRID) and np.isfinite(fit["nll"]).all()
            and fit["nll"].shape == (2, 4, 12, 128, 81), "wrong calibration array")
    require(np.array_equal(GRID[fit["nll"].mean(-2).argmin(-1)], entry["fitted"]),
            "changed estimates")
    return entry, fit["nll"]


def fit(folder, check=False):
    plan()
    inputs = sources()
    agents = list(models(SEEDS))
    losses = []
    tracked = ["data/receipt.json"]
    for key in CALIBRATION:
        rows = catalog(folder/"data", key)
        records = collect(rows, key, agents)
        filename = f"records/{key}.npz"
        write(folder/filename, check, **records)
        losses.append(likelihood(records))
        tracked.extend([filename, f"data/{key}.jsonl.gz"])
    nll = np.stack(losses)
    fitted = GRID[nll.mean(-2).argmin(-1)]
    tracked.append("fitting.npz")
    write(folder/"fitting.npz", check, nll=nll, grid=GRID)
    require(sources() == inputs, "inputs changed")
    lock = dict(inputs=inputs, protocol=PROTOCOL, domains=list(CALIBRATION), seeds=list(SEEDS),
                policies=list(POLICIES), files={name: sha(folder/name) for name in tracked},
                fitted=fitted.tolist(), historical=[float(t) for _, _, t in agents])
    save_json(folder/"scales.json", lock, check)
    verify_lock(folder)
    print("Calibration verified", fitted.shape, sha(folder/"scales.json"), flush=True)


def test(folder, cohorts, check=False):
    verify_lock(folder)
    agents = list(models(SEEDS))
    for key in cohorts:
        require(key in TEST, "unknown test split")
        rows = catalog(folder/"data", key)
        record = collect(rows, key, agents)
        file = folder/f"records/{key}.npz"
        write(file, check, **record)
        save_json(folder/f"records/{key}.json",
                  dict(scales=sha(folder/"scales.json"), data=sha(folder/f"data/{key}.jsonl.gz"),
                       records=sha(file), trials=record["truth"].size), check)
        print("Recorded", key, record["truth"].size, "verdicts", flush=True)
    verify_lock(folder)


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohorts", nargs="+", choices=TEST)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        if args.cohorts:
            parser.error("fit requires both calibration cohorts")
        fit(args.folder, args.check)
    else:
        test(args.folder, args.cohorts or TEST, args.check)
