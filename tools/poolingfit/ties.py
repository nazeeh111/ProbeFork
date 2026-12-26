"""Can a first parameter gradient identify the convention for coordinate ties?

The test uses only training menus. Exact maximizer sets can differ across the
two numerical implementations. Keep both sets and test whether the differing
indices have identical opening inputs up to a swap of the two response cells.
"""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tools.bindingfit import require
from tools.bindingfit.literal import objective
from tools.bindingfit.net import cpu, create, expected
from tools.bindingfit.optimizer import arrays
from tools.bindingfit.records import load, same, verify_inputs

from . import FOLDER, SEEDS
from .actor import scores
from .adjoint import network, reduce_messages
from .optimizer import prepare, schedule


def classes(root):
    """Group test embeddings with exactly equal two-cell inputs, in either order."""
    a = root[:, :, :, :, None]
    b = root[:, :, :, None, :]
    direct = np.all(a == b, axis=(-1, -2))
    swapped = np.all(a == b[..., ::-1, :], axis=(-1, -2))
    return np.argmax(direct | swapped, axis=-1)


def mixed(mask, classes):
    """Does at least one selected index have different inputs from the first?"""
    first = mask & (mask.cumsum(3) == 1)
    tags = classes[..., None]
    reference = (tags*first).sum(3, keepdims=True)
    return ((tags != reference) & mask).any(3)


def numpy_messages(initial, batch, words, target):
    saved = {}

    def capture(v, z, valid, rule):
        saved["v"] = v
        return reduce_messages(v, z, valid, rule)

    logits, back = network(initial, batch, "max", reducer=capture)
    gradients, _ = back(objective(words, logits, "joint").gradient)
    require(np.allclose(target, gradients.checked(initial)[1], atol=2.e-12, rtol=0),
            "manual maximum gradient")
    return saved["v"]


def alternate_torch(params, batch):
    """Arrange to take the first winner instead of evenly sharing the derivative."""
    def affine(name, x):
        return F.linear(x, params[name+".weight"], params.get(name+".bias"))

    histogram = torch.zeros(5, dtype=torch.long)
    raw, mid, end = scores(params, batch, "max", histogram)
    cells = F.silu(affine("cell", batch.opening))
    messages = F.silu(affine("follow", cells.sum(4)))
    diagonal = torch.eye(5, dtype=torch.bool)[None, :, None, :, None]
    peak = messages.masked_fill(diagonal, -torch.inf).max(3).values
    out = affine("opening.2", F.silu(affine("opening.0", peak)))[..., 0].sum(2)
    require(torch.equal(out, raw), "different forward maximum")
    loss = -expected((out, mid, end), batch).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True, foreach=False)
    other = np.concatenate([p.grad.numpy().ravel() for p in params.values()])
    return messages.detach().numpy(), histogram.numpy(), other


def winning(v):
    other = ~np.eye(v.shape[1], dtype=bool)[None, :, None, :, None]
    top = np.where(other, v, -np.inf).max(3, keepdims=True)
    mask = other & (v == top)
    return mask, np.bincount(mask.sum(3).ravel(), minlength=5)


def example(seed, index, left, right, first, second):
    i, j, b, h = map(int, index)
    chosen = first[i, j, b, :, h] | second[i, j, b, :, h]
    keep = np.flatnonzero(chosen)
    return {
        "seed": seed, "batch_index": i, "opening": j, "answer": b, "coordinate": h,
        "tests": keep.tolist(),
        "torch_values": [float(x).hex() for x in left[i, j, b, keep, h]],
        "numpy_values": [float(x).hex() for x in right[i, j, b, keep, h]],
    }


def check(folder, pilot):
    cpu()
    weights, words, data, _ = prepare()
    seeds = [233] if pilot else SEEDS
    torch_hist, numpy_hist = np.zeros((2, 5), dtype=np.int64)
    common = 0
    mixed_torch, mixed_numpy, changed, mixed_changed = 0, 0, 0, 0
    passed = []
    exact = []
    differences = []
    msg_error, gradient_error = 0.0, 0.0
    for seed in seeds:
        draw = schedule(seed, weights)
        ids = np.repeat(2*draw[0][0], 2)
        ids[1::2] += 1
        params = create(seed)
        init = arrays(params)
        verify_inputs(folder, seed, init, draw)
        target = load(folder / f"training/max-{seed}.npz")["gradient_0"]
        batch = data.batch(ids)
        tags = classes(np.asarray(batch.opening))
        right = numpy_messages(init, batch, words[ids], target)
        left, hist, alternate = alternate_torch(params, batch)
        require(np.allclose(left, right, atol=2.e-12, rtol=0), "different messages")
        msg_error = max(msg_error, float(np.abs(left-right).max()))
        gradient_error = max(gradient_error, float(np.abs(target-alternate).max()))
        if np.allclose(target, alternate, atol=2.e-12, rtol=0):
            passed.append(seed)
        if target.tobytes() == alternate.tobytes():
            exact.append(seed)
        first, h = winning(left)
        second, k = winning(right)
        require(np.array_equal(hist, h), "PyTorch maximum count mismatch")
        torch_hist += h
        numpy_hist += k
        different = (first != second).any(3)
        changed += int(different.sum())
        common += int((~different).sum())
        mixed_torch += int(mixed(first, tags).sum())
        mixed_numpy += int(mixed(second, tags).sum())
        cross = mixed(first | second, tags) & different
        mixed_changed += int(cross.sum())
        for address in np.argwhere(different):
            item = example(seed, address, left, right, first, second)
            item["mixed_inputs"] = bool(cross[tuple(address)])
            differences.append(item)
    require(common + changed == len(seeds)*64*5*2*12, "coordinate count")
    require(len(differences) == changed, "difference count")
    raw = "".join(json.dumps(item, sort_keys=True)+"\n" for item in differences).encode()
    return {
        "first_updates": len(seeds), "coordinates": common + changed,
        "torch_multiplicity": torch_hist.tolist(), "numpy_multiplicity": numpy_hist.tolist(),
        "changed_maximizer_sets": changed, "changes_across_unequal_inputs": mixed_changed,
        "torch_ties_across_unequal_inputs": mixed_torch,
        "numpy_ties_across_unequal_inputs": mixed_numpy,
        "first_winner_compatible_seeds": passed, "first_winner_exact_seeds": exact,
        "largest_message_discrepancy": msg_error,
        "largest_first_winner_gradient_discrepancy": gradient_error,
        "first_difference": differences[0] if differences else None,
        "raw_difference_sha256": sha256(raw).hexdigest(),
    }, raw


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    cmd.add_argument("--pilot", action="store_true")
    cmd.add_argument("--emit", action="store_true")
    cmd.add_argument("--raw", type=Path, help="new gzip file for all changed coordinates")
    args = cmd.parse_args()
    result, raw = check(args.folder, args.pilot)
    if not args.emit:
        filename = "ties-pilot.json" if args.pilot else "ties.json"
        same(result, json.loads(Path(__file__).with_name(filename).read_bytes()),
             "tie observations")
        archived = Path(__file__).with_name(filename).with_suffix(".jsonl.gz")
        require(gzip.decompress(archived.read_bytes()) == raw, "tie discrepancies")
    if args.raw:
        with args.raw.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    print(json.dumps(result, indent=2, sort_keys=True))
