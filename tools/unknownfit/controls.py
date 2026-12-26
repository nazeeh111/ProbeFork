"""Check public inputs, all three objectives, stopping, symmetry and first derivatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import EXACT, METHODS, require, target
from .actor import bank, cpu, initialize, integrate, play, scores
from .check import public_check
from .circuits import ONES, training
from .derivative import ORDER, STATES, evaluate, evidence, heads
from .geometry import geometry
from .literal import all_worlds
from .optimizer import arrays


def close(actual, expected, name):
    require(np.allclose(actual, expected, rtol=0, atol=2.e-12), name)


def compare_objectives(first, second):
    close(first.loss, second.loss, "objective")
    close(first.rewards, second.rewards, "expected credits")
    for u, v in zip(first.derivatives, second.derivatives, strict=True):
        close(u, v, "score derivatives")


def central(params, data, method, names, noise, reference, gradient, rng):
    checks = 0
    for _ in range(4):
        direction = {k: rng.normal(size=x.shape) for k, x in params.items()}
        exact = sum((direction[k]*derivative).sum() for k, derivative in gradient.items())
        eps = 1.e-5
        samples = []
        for sign in (-eps, eps):
            candidate = {k: x + sign*direction[k] for k, x in params.items()}
            logits, _ = heads(candidate, data)
            result = evaluate(logits, data, method, names, noise)
            require(np.array_equal(result.actions, reference.actions), "unstable path")
            samples.append(result.loss)
        require(abs((samples[1]-samples[0])/(2*eps)-exact) <= 1.e-8,
                "central difference", method)
        checks += 1
    return checks


def control_case(pair, rng):
    table = geometry([pair])
    actor = initialize(257)
    theta = arrays(actor)
    names = rng.integers(0, 16, size=1)
    perturbations = rng.gumbel(size=(1, 2, 3, 7))
    paths, products, checks, components = 0, 0, 0, 0
    for masked in (False, True):
        public = evidence(table.words, masked)
        obs = bank(table, masked)
        public_check(public, obs)
        z, backward = heads(theta, public)
        direct, visits, joint = all_worlds(z, table.words[0].tolist())
        if not masked:
            paths, products = visits, joint
        for method in METHODS:
            if masked != (method == "masked"):
                continue
            actual = evaluate(z, public, method, names, perturbations)
            predicted = scores(actor, obs.features)
            for have, want in zip(predicted, z, strict=True):
                close(have.detach().numpy(), want, "head logits")
            if method in EXACT:
                win = integrate(predicted, obs, target(method))
                loss = -win.mean()
                compare_objectives(actual, direct[target(method)])
            else:
                acts, win, likelihood = play(predicted, obs, target(method),
                                             torch.from_numpy(names), torch.from_numpy(perturbations))
                credit = win-0.5
                if method == "partner":
                    credit = credit-0.5*credit.flip(0)
                require(np.array_equal(acts.numpy(), actual.actions), "actions")
                require(np.array_equal(credit.numpy(), actual.multiplier), "multipliers")
                loss = -(likelihood*credit).mean()
            close(win.detach().numpy(), actual.rewards, "reward")
            close(loss.item(), actual.loss, "loss")
            grads = torch.autograd.grad(loss, tuple(actor.values()))
            manual = backward(actual.derivatives)
            for key, grad in zip(theta, grads, strict=True):
                close(grad.numpy(), manual[key], "derivative " + key)
                components += grad.numel()
            checks += central(theta, public, method, names, perturbations, actual, manual, rng)
    return {"paths": paths, "conditional_path_pairs": products,
            "parameter_derivatives": components, "central_differences": checks}


def shuffle_columns(pairs, rng):
    order = rng.permutation(7)
    sign = rng.integers(2, size=7)
    new = np.asarray(pairs)[..., order] ^ (ONES*sign)
    return new, order, sign


def rename(pairs, rng, shared):
    sets = []
    for pair in pairs:
        row = rng.permutation(16).tolist()
        other = row if shared else rng.permutation(16).tolist()
        records = []
        for columns, order in zip(pair, (row, other), strict=True):
            records.append([sum(((x >> j) & 1) << k for k, j in enumerate(order)) for x in columns])
        sets.append(records)
    return sets


def correspondence(pairs, rng):
    count = 0
    params = initialize(257)
    original = geometry(pairs)
    for _ in range(5):
        renamed = rename(pairs, rng, False)
        changed = geometry(renamed)
        hidden = bank(changed, True)
        model = bank(original, True)
        for a, b in zip(hidden.features, model.features, strict=True):
            require(torch.equal(a, b), "masked row permutation")
        require(not np.array_equal(changed.counts[..., 2], original.counts[..., 2]),
                "no actual alignment change")
        common = rename(pairs, rng, True)
        swapped = np.asarray(common)[:, ::-1]
        new, order, sign = shuffle_columns(swapped, rng)
        dest = geometry(new)
        for masked in (False, True):
            first = bank(original, masked)
            last = bank(dest, masked)
            a = scores(params, first.features)
            b = scores(params, last.features)
            for d, layer in enumerate(STATES):
                index = []
                for s in layer:
                    old = tuple(sorted((int(order[j]), int(y ^ sign[j])) for j, y in s))
                    index.append(ORDER[d][old])
                require(torch.equal(first.masses[d][:, index], last.masses[d]), "mass permutation")
                if d:
                    close(first.features[d-1][:, index].numpy(), last.features[d-1].numpy(),
                          "feature permutation")
                if d == 3:
                    continue
                mask = first.legal[d][:, index][:, :, order]
                require(torch.equal(mask, last.legal[d]), "eligibility permutation")
                before = a[d][:, index][:, :, order][mask]
                after = b[d][mask]
                close(before.detach().numpy(), after.detach().numpy(), "mapped logit")
                count += before.numel()
    return count


def forced_stops():
    # Same probe, same reading. One specimen in setting zero and two in setting one.
    table = geometry([[[1, 0, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0]]])
    obs = bank(table, False)
    logits = [torch.zeros(x.shape, dtype=torch.float64) for x in obs.legal]
    names = torch.zeros(1, dtype=torch.long)
    noise = torch.zeros((1, 2, 3, 7), dtype=torch.float64)
    first, public, _ = play(logits, obs, 0, names, noise)
    second, assisted, _ = play(logits, obs, 1, names, noise)
    require(torch.equal(first, second) and first.tolist() == [[0, -1, -1]]*2, "same transcript")
    require(public.tolist() == [0., 0.] and assisted.tolist() == [1., 0.], "grader setting")
    # After isolating specimen zero, the two settings still disagree on test 1.
    extra = geometry([[[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0]]])
    actions, wins, _ = play(logits, bank(extra, False), 0, names, noise)
    require(actions.tolist() == [[0, 1, -1]]*2 and bool(wins.all()), "post-proof purchase")
    return {"same_history_public": public.tolist(), "same_history_assisted": assisted.tolist(),
            "post_proof": actions.tolist()}


def test():
    cpu()
    rng = np.random.default_rng(257)
    pairs, _ = training()
    for start in range(0, len(pairs), 64):
        table = geometry(pairs[start:start+64])
        for masked in (False, True):
            public_check(evidence(table.words, masked), bank(table, masked))
    empty = [[0]*7]*2
    short = [[1, 2, 4, 8, 0, 0, 1], [1, 2, 4, 8, 0, 0, 6]]
    return {
        "public_histories_per_view": len(pairs)*sum(map(len, STATES)),
        "mapped_legal_scores": correspondence(pairs[:10], rng),
        "forced": forced_stops(),
        "constant": control_case(empty, rng),
        "toy": control_case(short, rng),
        "first_training_pair": control_case(pairs[0], rng),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    report = test()
    if not args.emit:
        reference = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(reference == report, "control observations")
    print(json.dumps(report, indent=2, sort_keys=True))
