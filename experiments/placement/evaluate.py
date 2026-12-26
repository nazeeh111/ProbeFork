"""Evaluate after every final fit. All evidence lives at instrument granularity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from experiments.merge import load as tensors
from experiments.unknown import evaluate as prior, model as base, train as earlier
from experiments.unknown.data import ROOT, require, sha
from probefork import LeafRule
from .generate import HERE, COHORTS, DATA, load
from .model import INITIAL, MODES, SEEDS, actors, banks, score, view
from .references import RULES, classical
from .train import PROTOCOL, check, examples

TEST = tuple(k for k in COHORTS if k != "train")
PREVIOUS = ROOT/"results/unknown"
METHODS = (*INITIAL, *MODES, "previous")


def params(layer, path):
    layer.load_state_dict({k: torch.from_numpy(x) for k, x in tensors(path).items()})
    return layer.eval()


def scalar(layer):
    return LeafRule.from_weights(*layer.weight.detach().flatten().tolist(), layer.bias.item())


def inventory(folder, pilot):
    """Check the complete fit roster without loading a transfer cohort."""
    seeds = (619,) if pilot else SEEDS
    old = base.SEEDS[:len(seeds)]
    roster, reports = [], {}
    for seed, prev in zip(seeds, old, strict=True):
        for mode in METHODS:
            label = f"{mode}-{prev if mode == 'previous' else seed}"
            if mode == "previous":
                earlier.check(PREVIOUS, prev, "specimen")
                reports[label] = sha(PREVIOUS / f"reports/specimen-{prev}.json")
                model = params(base.make(prev), PREVIOUS / f"fit/specimen-{prev}.npz")
            else:
                model = actors(seed, mode).eval()
                if mode in MODES:
                    check(folder, seed, mode, pilot)
                    reports[label] = sha(folder / f"reports/{label}.json")
                    params(model, folder / f"fit/{label}.npz")
            roster.append((label, mode, model))
    require(len(reports) == (len(MODES)+1)*len(seeds), "missing trained policy")
    return roster, reports


def catalogue(key):
    training = key == "pilot"
    rows = load("train" if training else key, recheck=not training)
    if training:
        rows = rows[:12]
    return (np.array([r["id"] for r in rows]), examples(rows),
            np.array([r["forced"] for r in rows], dtype=np.int16))


def invariant(bank):
    """Check exactly which child records are identical between the arrangements."""
    for name, record in bank.items():
        for tensor in (*record.legal, record.features[0]):
            require(torch.equal(tensor[::2], tensor[1::2]), "different opening record", name)
        if name == "masked":
            for x in record.features:
                require(torch.equal(x[::2], x[1::2]), "masked alignment leaked")
        for x in record.credits:
            require(torch.equal(x[::2, :, 1:], x[1::2, :, 1:]), "side scores changed")


@torch.no_grad()
def maximize(mode, model, bank):
    if mode == "previous":
        return prior.maximizers(model, bank["full"])
    batch = bank[view(mode)]
    logits = score(model, batch.features, batch.legal, mode)
    masks = []
    for q, ok in zip(logits, batch.legal, strict=True):
        values = np.rint(q.numpy()*1e6)
        require(np.isfinite(values).all(), "non-finite control")
        valid = ok.numpy()
        vals = np.where(valid, values, -np.inf)
        flags = valid & (vals == vals.max(axis=-1, keepdims=True))
        masks.append(np.packbits(flags, axis=-1, bitorder="little")[..., 0])
    return np.concatenate(masks, axis=1)


def tie_envelope(masks, bank):
    """Public extrema when each history can resolve its own ties arbitrarily."""
    credit = tuple(v[:, :, 0].numpy().astype(np.int16) for v in bank.credits)
    low, high = [], []
    for start in range(0, len(masks), 8):
        active = masks[start:start+8]
        lo = hi = np.broadcast_to(credit[-1], (len(active), *credit[-1].shape))
        for d in (2, 1, 0):
            begin = (0, 1, 15)[d]
            actions = active[:, :, begin:base.ENDS[d]]
            valid = ((actions[..., None] >> np.arange(7, dtype=np.uint8)) & 1).astype(bool)
            indices = base.EDGES[d][0].numpy()
            a, b = indices[:, :, 0], indices[:, :, 1]
            minimum = np.where(valid, lo[:, :, a]+lo[:, :, b], 127).min(axis=3)
            maximum = np.where(valid, hi[:, :, a]+hi[:, :, b], -1).max(axis=3)
            lo = np.where(actions, minimum, credit[d])
            hi = np.where(actions, maximum, credit[d])
        low.append(lo[:, :, 0])
        high.append(hi[:, :, 0])
    return np.vstack(low), np.vstack(high)


def audit(trace, values, actions, labels, forced, low, high):
    prior.verify_controls(trace, values)
    wins = trace["specimen"].sum(2)
    require(np.array_equal(wins[labels.index("shared")], values["common"]), "shared opening")
    require(np.all((low <= wins[len(RULES):]) & (wins[len(RULES):] <= high)),
            "outside tie bounds")
    require(np.all((0 <= low) & (low <= high) & (high <= values["specimen"])), "tie range")
    starts = actions[:, :, 0]
    require(starts[len(RULES):].min() >= 0, "unexpected learned root stop")
    for i, label in enumerate(labels):
        if label.split("-")[0] in ("near", "masked", "previous", "shared"):
            require(np.array_equal(starts[i, ::2], starts[i, 1::2]), "opening mismatch", label)
            require(np.all(wins[i].reshape(-1, 2).sum(1) <= forced.sum(1).max(1)),
                    "exceeded common ceiling", label)
    require(np.array_equal(actions[labels.index("ordinary"), ::2],
                           actions[labels.index("ordinary"), 1::2]), "ordinary tree")
    require(np.all(forced.max(2).sum(1) > forced.sum(1).max(1)), "inclusion failure")
    oracle = wins[labels.index("specimen")]
    require(np.all(wins <= oracle), "unsupported success")
    require(np.all(trace["spent"] <= 3), "over budget")


def evaluate(folder, pilot=False, check_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    roster, reports = inventory(folder, pilot)
    labels = [*RULES, *(name for name, _, _ in roster)]
    rng = np.random.default_rng(260091)
    manifest = dict(plan=PROTOCOL, pilot=pilot, labels=labels, reports=reports, archives={},
                    code={name: sha(HERE/name) for name in
                          ("evaluate.py", "references.py", "../unknown/evaluate.py",
                           "../unknown/references.py", "../../tools/unknownavoid/classical.py")},
                    cohort=sha(DATA/"receipt.json"))
    hand = actors(19, "plan")
    with torch.no_grad():
        hand.weight[:] = torch.tensor([[3., 1.]], dtype=torch.float64)
        hand.bias.fill_(-2.)
    for key in (("pilot",) if pilot else TEST):
        ids, columns, forced = catalogue(key)
        priority = np.repeat(np.array([rng.permutation(7) for _ in ids],
                                      dtype=np.int8), 2, axis=0)
        start = process_time()
        bank = banks(columns)
        invariant(bank)
        constructed = process_time()
        values, regular = classical(columns, priority, forced)
        control = maximize("plan", hand, bank)
        hand_tree = prior.deploy(control[None, ...], priority)
        planned = process_time()
        masks = np.stack([maximize(mode, model, bank) for _, mode, model in roster])
        trees = prior.deploy(masks, priority)
        actions = np.concatenate([regular, hand_tree, trees], axis=0)
        require(actions.shape == (len(labels), len(columns), 7), "roster misalignment")
        scored = process_time()
        low, high = tie_envelope(masks, bank["scalar"])
        replay = prior.traces(actions, columns)
        audit(replay, values, actions, labels, forced, low, high)
        verified = process_time()
        data = dict(ids=ids, columns=columns, priority=priority, roster=np.array(labels),
                    maximizers=masks, actions=actions, forced=forced, low=low, high=high, **replay)
        for group, content in (("deployment", data), ("reference", values)):
            name = f"{group}/{key}.npz"
            manifest["archives"][name] = prior.save(folder/name, check_only, **content)
        name = f"time/{key}.json"
        if not check_only and not (folder/name).exists():
            earlier.record(folder/name, dict(projection=constructed-start,
                           classical=planned-constructed, learned=scored-planned,
                           verification=verified-scored))
        require(min(json.loads((folder/name).read_bytes()).values()) > 0, "timing")
        manifest["archives"][name] = sha(folder/name)
        print(key, len(ids), "systems,", len(labels)*len(ids)*64, "paths,",
              round(verified-start, 4), "CPU seconds", flush=True)
        del bank, data, masks, actions, replay
    dest = folder/"evaluation.json"
    require(not check_only or dest.is_file(), "missing manifest")
    earlier.record(dest, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder, args.pilot, args.check)
