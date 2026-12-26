"""Numerical checks, independently packed source columns and deliberate corruptions."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from tools.placementfit.__main__ import compare, fingerprint
from tools.placementfit.cells import NATURAL, ROOT, require
from tools.placementfit.controls import objective, streams
from tools.placementfit.fit import fit, init

from . import METHODS, SEEDS, SIZE, TRAINING
from .audit import audit
from .inputs import circuits, iid, pools
from .reconstruct import features, record, schedule


def reject(check, *args):
    try:
        check(*args)
    except ValueError:
        return
    raise AssertionError("accepted a deliberate error")


def interventions(data):
    old = data["circuit"]
    order = np.random.default_rng(261410).permuted(
        np.broadcast_to(np.arange(16), (SIZE, 1, 7, 16)), axis=-1
    )
    for i, left_right in enumerate(old.tolist()):
        for j, perm in enumerate(order[i, 0].tolist()):
            for setting, src in enumerate(left_right):
                literal = sum(((src[j] >> s) & 1) << t for t, s in enumerate(perm))
                require(literal == data["shuffle"][i, setting, j], "permutation direction")
    require(np.array_equal(data["fixed"][:, 0], old[:, 0]), "first position")
    require(np.array_equal(data["fixed"][:, 1], old[:, 0]), "second position")

    # Exercise simultaneous collisions, with a second redraw needed in one row.
    zeros = np.zeros((SIZE, 1, 7), dtype=np.int64)
    slots = np.arange(SIZE) % 7
    replacements = np.ones(SIZE, dtype=np.int64)
    replacements[[17, 123, 431]] = 0
    fake = Mock()
    fake.integers.side_effect = [zeros, slots, replacements, [9, 0, 10], [11]]
    result = iid(fake)
    replacements[[17, 123, 431]] = [9, 11, 10]
    require(np.array_equal(result[np.arange(SIZE), 1, slots], replacements), "redraw order")


def numerical(seed, mode, grid, batch, trace):
    """Differentiate a NumPy calculation of first-step trajectory probabilities."""
    start = np.concatenate([p.detach().numpy().ravel() for p in init(seed, mode).values()])
    choices = (trace["actions"][0], batch[1][0].numpy()) if mode == "sample" else None

    def cost(weights):
        return -objective(weights, grid, batch[0][0], mode, choices)

    err = abs(cost(start) - trace["loss"][0])
    eps = 5e-8
    g = np.array([(cost(start + d) - cost(start - d)) / (2 * eps) for d in eps * np.eye(3)])
    clipped = g * min(1.0, 1 / (np.linalg.norm(g) + 1e-6))
    delta = np.max(np.abs(clipped - trace["first"]))
    require(err < 2e-12 and delta < 1e-7, mode, "objective or derivative", err, delta)
    return float(err), float(delta)


def check(path, scratch, earlier, seeds):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    columns, identity = circuits(path, 105000000 if earlier else 145000000)
    if earlier:
        require(identity == NATURAL, "earlier catalog")
    data = pools(columns)
    interventions(data)
    print("Catalog", identity, flush=True)
    grids = features(data)
    for seed in seeds:
        check_seed(seed, scratch, data, identity, grids)
    print(
        f"{len(seeds)} seed(s), 8 conditions each. Rejected {40 * len(seeds)} deliberate changes."
    )


def check_seed(seed, scratch, data, identity, grids):
    streams(seed)
    draws, whole = schedule(seed)
    batch = tuple(x[:8] for x in whole)
    draws = {k: x[:8] for k, x in draws.items() if k != "natural_gumbel"}
    for label, grid in grids.items():
        for mode in METHODS:
            tag = f"{mode}-{label}-{seed}"
            arrays, stamp = record(scratch, tag, identity, partial(fit, mode, seed, grid, batch))
            again, reread = record(scratch, tag, identity)
            require(stamp == reread and fingerprint(arrays) == fingerprint(again), "resume")
            reject(record, scratch, tag, "different catalog")
            weights = {key: arrays.pop(key) for key in ("weight", "bias")}
            spent = audit(mode, data[label], draws, weights, arrays)
            loss, grad = numerical(seed, mode, grid, batch, arrays)
            print(
                tag,
                "first loss error",
                loss,
                "max gradient error",
                grad,
                "purchases",
                spent,
                flush=True,
            )
            perturbed = np.nextafter(weights["weight"], np.inf)
            reject(compare, weights, {**weights, "weight": perturbed}, tag)
            reject(compare, arrays, {**arrays, "last": arrays["last"].reshape(1, 3)}, tag)
            if mode == "sample":
                for field in ("actions", "rewards", "baseline", "multiplier"):
                    damaged = arrays[field].copy()
                    damaged.flat[0] = -1 if field == "actions" else damaged.flat[0] + 1
                    reject(audit, mode, data[label], draws, weights, {**arrays, field: damaged})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scratch", type=Path, help="fresh path to retain short fit records")
    cli.add_argument("--all", action="store_true", help="repeat for all 24 seeds")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--train", type=Path, default=TRAINING)
    source.add_argument("--earlier", action="store_true", help="use earlier unknown circuits")
    args = cli.parse_args()
    args.scratch.mkdir(parents=True)
    training = ROOT / "results/unknown/data/train.jsonl.gz" if args.earlier else args.train
    check(training, args.scratch, args.earlier, SEEDS if args.all else SEEDS[:1])
