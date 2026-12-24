"""Independent NumPy derivatives for each correspondence run's first batch.

Use the same sampled paths and apply the chain rule to the whole numerical
scorer. Reconstruct credits from literal pairs. Uniform cyclic shifts integrate
each episode's opposite return exactly because every partner occurs once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools import check_contexts as ref
from tools.gradcheck import backward

from . import fit
from .cohorts import check, raw


def pair_values(r, permutations):
    """Score the endpoints of 48 undirected edges, indexed by their left side."""
    values = np.empty(96, float)
    for k, order in enumerate(permutations):
        for i, j in enumerate(order):
            source = 32 * k + 2 * i
            target = 32 * k + 2 * int(j) + 1
            values[source] = values[target] = r[source] * r[target]
    return values


def check_seed(folder, pairs, bank, seed):
    index, _, columns, truth, _, order, _ = next(fit.draws(pairs, seed))
    records = {name: fit.read_run(folder, name, seed, pairs, bank) for name in fit.MODES}
    common = records["own"][2]
    actor = ref.actor(seed, bank)
    live = np.full(96, 65535, np.uint32)
    matrices, masks, actions = [], [], []
    for stage in range(3):
        x, valid = ref.inputs(columns, live, 3 - stage)
        action = common["tests"][0, :, stage].astype(int)
        check(np.array_equal(valid.any(1), action >= 0), "padding")
        valid[action < 0, 0] = True
        action[action < 0] = 0
        check(np.all(valid[np.arange(96), action]), "illegal reading")
        matrices.append(x.numpy())
        masks.append(valid)
        actions.append(action)
        c = columns[np.arange(96), action]
        live &= np.where((c >> truth) & 1, c, 65535 ^ c)
    cut = columns & live[:, None]
    won = np.all((cut == 0) | (cut == live[:, None]), axis=1).astype(float)
    offsets = [np.tile((np.arange(16) + j) % 16, (3, 1)) for j in range(16)]
    credits = {
        "own": won,
        "aligned": pair_values(won, offsets[0]),
        "shuffled": pair_values(won, order),
        "averaged": np.mean([pair_values(won, perm) for perm in offsets], axis=0),
    }
    state = {k: t.numpy().astype(float) for k, t in actor.state_dict().items()}
    derivative = backward.differentiate(
        state, np.vstack(matrices), np.vstack(masks), np.concatenate(actions)
    )
    gaps = []
    for mode, (_, logs, arrays, _) in records.items():
        check(
            np.array_equal(arrays["indices"][0], index)
            and np.array_equal(arrays["permutation"][0], order),
            "different draws",
        )
        check(
            np.array_equal(common["tests"][0], arrays["tests"][0])
            and np.array_equal(won, arrays["reward"][0]),
            "different first trajectories",
        )
        scale = credits[mode] - 0.5
        check(np.array_equal(scale, arrays["multiplier"][0]), "different first credit")
        gradients = derivative(np.tile(scale, 3))
        flat = np.concatenate([gradients[k].ravel() for k, _ in actor.named_parameters()])
        check(flat.size == 28033, "missing trainable parameter")
        norm = np.linalg.norm(flat)
        logged = logs[1]["norm"]
        check((norm > 1) == (logged > 1), "different clipping status")
        vector = flat * min(1, 1 / (norm + 1e-6))
        gaps.append(
            [
                abs(norm - logged) / norm,
                np.linalg.norm(vector - arrays["gradient"]) / np.linalg.norm(vector),
            ]
        )
    return np.array(gaps)


def verify(folder):
    pairs, bank = fit.load_inputs()
    check(len(fit.SEEDS) == 12, "seed count")
    delta = np.stack([check_seed(folder, pairs, bank, s) for s in fit.SEEDS])
    check(np.max(delta) < 1e-4, "different first derivatives")
    return {
        "program": raw(Path(__file__)),
        "adjoint": raw(Path(backward.__file__)),
        "first_gradients": 48,
        "components_per_gradient": 28033,
        "max_relative_raw_norm_error": float(delta[:, :, 0].max()),
        "max_relative_clipped_vector_error": float(delta[:, :, 1].max()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=fit.FOLDER)
    print(json.dumps(verify(p.parse_args().folder), indent=2, allow_nan=False))
