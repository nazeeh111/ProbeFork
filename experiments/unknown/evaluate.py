"""Check sealed checkpoints and score all 32 physical worlds of each pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from experiments import catalog
from experiments.merge import load as tensors, write_npz
from probefork import Table

from .data import COHORTS, HERE, PAIRS, load, require, sha
from .model import (EDGES, MODES, SEEDS, STEPS, encode, make, scores)
from .references import RULES, baseline
from .train import DATA, PROTOCOL, check, columns, record

INITIAL = ("initial", "initial_masked")
TEST = tuple(k for k in COHORTS if k != "train")


def models(folder, seeds, steps):
    """Each label binds one trained or initialized model and its prescribed interface."""
    for seed in seeds:
        for mode in (*INITIAL, *MODES):
            model = make(seed)
            if mode in MODES:
                check(folder, seed, mode, steps)
                state = tensors(folder / f"fit/{mode}-{seed}.npz")
                model.load_state_dict({k: torch.from_numpy(x) for k, x in state.items()})
            model.eval()
            yield f"{mode}-{seed}", model, mode in ("masked", "initial_masked")


def systems(key, pilot):
    if pilot:
        x = columns()[:32]
        return ["pilot-"+str(i) for i in range(len(x))], x
    observations = load(DATA / f"{key}.jsonl.gz", key)
    receipt = json.loads((DATA/"receipt.json").read_bytes())["generated"][key]
    require(catalog.digest(observations) == receipt["logical"], "changed transfer cohort")
    cols = np.array([[r["columns"][k] for k in PAIRS] for r in observations], np.int64)
    require(np.all((cols[:, 0] != cols[:, 1]).sum(-1) == 1), "changed slot")
    return [r["id"] for r in observations], cols


def reference(cols, priority):
    outcomes = []
    trees = []
    for xy, order in zip(cols, priority, strict=True):
        panels = tuple(Table(16, tuple(map(int, x))) for x in xy)
        stats, actions = baseline(panels, order)
        outcomes.append(stats)
        trees.append(actions)
    return ({k: np.array([r[k] for r in outcomes], np.int32) for k in outcomes[0]},
            np.array(trees, dtype=np.int8).transpose(1, 0, 2))


@torch.no_grad()
def maximizers(model, bank):
    """Bit masks at every history of zero, one or two observations."""
    masks = []
    for x, legal in zip(scores(model, bank), bank.legal, strict=True):
        values = np.rint(x.numpy()*1e6)
        require(np.isfinite(values).all(), "nonfinite inference")
        ranks = np.where(legal.numpy(), values, -np.inf)
        flags = (ranks == ranks.max(-1, keepdims=True)) & legal.numpy()
        masks.append(np.packbits(flags, axis=-1, bitorder="little")[:, :, 0])
    return np.concatenate(masks, axis=1)


def deploy(masks, priority):
    """Compile the choices at reachable histories to a binary decision tree."""
    policies, size, _ = masks.shape
    systems = np.arange(size)
    ranks = np.full((size, 128), -1, np.int8)
    for j in priority.T[::-1]:
        keep = (np.arange(128)[None, :] >> j[:, None]) & 1
        ranks = np.where(keep, j[:, None], ranks)
    out = np.full((policies, size, 7), -1, np.int8)
    batch = np.arange(policies)[:, None]

    def build(d, node, index, reached):
        tie = masks[batch, systems, (0, 1, 15)[d]+index]
        choice = np.where(reached, ranks[systems, tie], -1)
        out[:, :, node] = choice
        if d < 2:
            for b in (0, 1):
                next_index = EDGES[d][0].numpy()[index, choice.clip(min=0), b]
                build(d+1, node*2+1+b, next_index, choice >= 0)

    build(0, 0, 0, True)
    return out


def traces(trees, cols):
    """Replay by public bit-mask intersection, independent of training states."""
    worlds = np.arange(32)
    tests = cols[:, 0] | (cols[:, 1] << 16)
    size = len(cols)
    require(trees.shape[1:] == (size, 7), "tree shape")
    systems = np.arange(size)
    tail = np.zeros((len(trees), size, 32), dtype=np.uint32)
    spent = np.zeros_like(tail, dtype=np.uint8)

    def replay(live, d, node):
        j = trees[:, :, node] if d < 3 else np.full_like(live, -1)
        require(np.all((j >= -1) & (j < 7) & ((j < 0) | (live != 0))), "illegal action")
        end = np.where(j < 0, live, 0)
        on = (end[:, :, None] >> worlds) & 1
        np.copyto(tail, end[:, :, None], where=on.astype(bool), casting="unsafe")
        np.copyto(spent, d, where=on.astype(bool))
        if d < 3:
            mask = np.where(j >= 0, live, 0)
            one = mask & tests[systems, np.maximum(0, j)]
            require(np.all((mask == 0) | ((one != mask) & (one != 0))), "non-split")
            replay(mask ^ one, d+1, 2*node+1)
            replay(one, d+1, 2*node+2)

    replay(np.full(trees.shape[:2], 2**32-1, np.int64), 0, 0)
    require(np.all((tail >> worlds) & 1), "missing true world")
    a, b = tail & 65535, tail >> 16
    specimen = np.bitwise_count(a | b) == 1
    assisted = np.bitwise_count(np.where(worlds < 16, a, b)) == 1
    require(np.all(assisted | ~specimen), "invalid evidence gain")
    complete = np.full((size, 32), 2**32-1, np.int64)
    for test in tests.T:
        response = (test[:, None] >> worlds) & 1
        complete &= np.where(response, test[:, None], ~test[:, None])
    joint = tail == complete
    # Status assuming just one instrument. Code 0 inconsistent, 1 inconclusive,
    # 2 conclusive and supported publicly, 3 unsupported but lucky, 4 false.
    def assumed(v):
        guessed = ((v >> (worlds % 16)) & 1).astype(bool)
        return np.select([v == 0, np.bitwise_count(v) != 1, specimen, guessed],
                         [0, 1, 2, 3], 4).astype(np.uint8)
    return dict(live=tail, spent=spent, joint=joint, assisted=assisted, specimen=specimen,
                identified=joint & (np.bitwise_count(tail) == 1),
                assumed_left=assumed(a), assumed_right=assumed(b))


def save(path, check_only, **values):
    if check_only:
        require(path.is_file(), "missing archive", path)
    write_npz(path, **values)
    return sha(path)


def verify_controls(trace, optimum):
    for name in ("assisted", "specimen", "joint"):
        idx = RULES.index(name)
        scores = trace[name].sum(2)
        require(np.all(scores <= optimum[name]), "above optimum", name)
        require(np.array_equal(scores[idx], optimum[name]), "optimum mismatch", name)
        require(np.array_equal(trace["spent"][idx].sum(1), optimum[name+"_cost"]),
                "minimum cost mismatch", name)
    require(np.array_equal(trace["specimen"][RULES.index("fixed")].sum(1), optimum["fixed"]),
            "fixed plan")
    actual = trace["specimen"][RULES.index("assisted")].sum(1)
    require(np.all((optimum["cheap_low"] <= actual) & (actual <= optimum["cheap_high"])),
            "outside assisted envelope")


def evaluate(folder, pilot=False, check_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Complete all checks before opening any evaluation inputs.
    seeds, steps = ((257,), 8) if pilot else (SEEDS, STEPS)
    actors = list(models(folder, seeds, steps))
    require(len(actors) == len(seeds)*(len(MODES)+2), "missing condition")
    roster = np.array([*RULES, *(name for name, _, _ in actors)])
    rng = np.random.default_rng(250151)
    manifest = dict(plan=PROTOCOL, steps=steps, seeds=seeds, labels=roster.tolist(),
                    code={k: sha(HERE/k) for k in ("evaluate.py", "references.py")},
                    archives={}, reports={})
    manifest["seeds"] = list(seeds)
    for seed in seeds:
        for mode in MODES:
            k = f"{mode}-{seed}"
            manifest["reports"][k] = sha(folder / f"reports/{k}.json")
    for key in (("pilot",) if pilot else TEST):
        ids, x = systems(key, pilot)
        priority = np.array([rng.permutation(7) for _ in ids], dtype=np.int8)
        start = process_time()
        bank = [encode(x, masked=flag) for flag in (False, True)]
        require(all(torch.equal(a, b) for a, b in zip(bank[0].credits, bank[1].credits,
                                                       strict=True)), "changed objective")
        encoded = process_time()
        estimates, base = reference(x, priority)
        planned = process_time()
        sets = np.stack([maximizers(model, bank[int(masked)]) for _, model, masked in actors])
        learned = deploy(sets, priority)
        trained = process_time()
        trees = np.concatenate([base, learned], axis=0)
        results = traces(trees, x)
        verify_controls(results, estimates)
        verified = process_time()
        for stage, values in (("reference", estimates), ("deployment", dict(
                ids=np.array(ids), columns=x, priority=priority, roster=roster,
                actions=trees, maximizers=sets, **results))):
            rel = f"{stage}/{key}.npz"
            manifest["archives"][rel] = save(folder/rel, check_only, **values)
        timing = folder / f"time/{key}.json"
        if not timing.exists() and not check_only:
            record(timing, dict(projection=encoded-start, classical=planned-encoded,
                                neural=trained-planned, replay=verified-trained))
        require(min(json.loads(timing.read_bytes()).values()) > 0, "timing")
        manifest["archives"][f"time/{key}.json"] = sha(timing)
        print(key, len(actors), "neural conditions,", trees.shape[0]*len(x)*32,
              "paths,", round(verified-start, 3), "CPU s", flush=True)
    fn = folder/"evaluation.json"
    require(not check_only or fn.exists(), "missing manifest")
    record(fn, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    evaluate(args.folder, args.pilot, args.check)
