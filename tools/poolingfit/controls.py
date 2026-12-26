"""Exercise complete small histories, derivative directions and signed relabelings."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from tools.bindingfit import require
from tools.bindingfit.literal import objective
from tools.bindingfit.net import cpu, create, encode, expected, sample
from tools.bindingfit.optimizer import arrays
from tools.bindingfit.population import project_counts, training
from tools.bindingfit.records import same

from . import MODES, POOLS, pool
from .actor import scores
from .adjoint import network
from .reductions import close, max_controls, route_controls


def all_branches(words, width, data):
    """Check every legal set against direct filtering, including impossible readings."""
    counts = {"empty": 0, "singleton": 0, "nonterminal": 0}
    for depth in range(3):
        for slot in product(range(len(words)), *([range(width), (0, 1)]*depth)):
            live = list(map(int, words[slot[0]]))
            for j, b in zip(slot[1::2], slot[2::2], strict=True):
                live = [value for value in live if ((value >> j) & 1) == b]
            actual = [len({(w >> j) & 1 for w in live}) == 2 for j in range(width)]
            require(np.array_equal(data.valid[depth][slot].numpy(), actual), "legal set", slot)
            status = "empty" if not live else "singleton" if len(live) == 1 else "nonterminal"
            counts[status] += 1
    return counts


def configuration(words, m, generator):
    data = encode(project_counts(words, m), "joint")
    coverage = all_branches(words, m, data)
    learner = create(233)
    values = arrays(learner)
    truth = generator.integers(len(words[0]), size=len(words)//2).repeat(2)
    noise = generator.gumbel(size=(len(words), 3, m))
    checked = 0
    gradients = 0
    for method in MODES:
        reduction = pool(method)
        credit = method if method not in POOLS else "joint"
        logits, backward = network(values, data, reduction)
        reference = objective(words, logits, credit, truth, noise)
        derivative, _ = backward(reference.gradient)
        prediction = scores(learner, data, reduction)
        for a, b in zip(prediction, logits, strict=True):
            close(a.detach().numpy(), b, "complete logits")
        if method in POOLS:
            wins = expected(prediction, data)
            loss = -wins.mean()
        else:
            actions, wins, logp = sample(prediction, data, torch.tensor(words, dtype=torch.long),
                                         torch.from_numpy(truth), torch.from_numpy(noise))
            coefficient = wins-0.5
            if method == "partner":
                coefficient = coefficient - 0.5*coefficient.flip(0)
            require(np.array_equal(actions.numpy(), reference.actions), "sampled history")
            require(np.array_equal(coefficient.numpy(), reference.multiplier), "sampled scale")
            loss = -(coefficient*logp).mean()
        close(wins.detach().numpy(), reference.wins, "expected payoff")
        close(loss.item(), reference.loss, "objective")
        grad = torch.autograd.grad(loss, tuple(learner.values()))
        for k, tensor in zip(learner, grad, strict=True):
            close(derivative.raw[k], tensor.numpy(), "adjoint through " + k)
            gradients += tensor.numel()
        for _ in range(3):
            direction = {k: generator.normal(size=v.shape) for k, v in values.items()}
            slope = sum((direction[k]*v).sum() for k, v in derivative.raw.items())
            eps = 1.e-5
            losses = []
            for change in (-eps, eps):
                p = {k: v + direction[k]*change for k, v in values.items()}
                alternate, _ = network(p, data, reduction)
                trial = objective(words, alternate, credit, truth, noise)
                require(np.array_equal(reference.actions, trial.actions), "changed sampled path")
                losses.append(trial.loss)
            require(abs((losses[1]-losses[0])/(2*eps)-slope) < 1.e-8,
                    "network central difference", method)
            checked += 1
    return {"derivatives": gradients, "directions": checked, "branches": coverage}


def relabel(words, width, generator):
    """Compare all logits under signed column permutations and row shuffles."""
    params = create(233)
    source = project_counts(words, width)
    original = encode(source, "joint")
    mapped = 0
    for _ in range(7):
        order = generator.permutation(width)
        flips = generator.integers(2, size=width)
        new = ((source.readings[..., order] ^ flips) @ (1 << np.arange(width)))
        changed = encode(project_counts(generator.permuted(new, axis=1), width), "joint")
        for rule in POOLS:
            a = scores(params, original, rule)
            b = scores(params, changed, rule)
            for h in range(3):
                index = np.indices(b[h].shape)
                old = [index[0]]
                for j in range(h):
                    test = index[1+2*j]
                    old.extend((order[test], index[2+2*j] ^ flips[test]))
                old.append(order[index[-1]])
                close(b[h].detach().numpy(), a[h].detach().numpy()[tuple(old)], "symmetry")
                mapped += b[h].numel()
    return mapped


def tests():
    cpu()
    _, words = training()
    random = np.random.default_rng(119)
    output = {"routing": route_controls(), "ties": max_controls()}
    fixtures = (
        ("early", np.array([[0, 1, 3], [0, 2, 4]], dtype="u1"), 3),
        ("toy", np.array([[0, 1, 2, 3, 7, 15], [0, 1, 2, 4, 6, 7]], dtype="u1"), 4),
        ("first_training_pair", words[:2], 5),
    )
    for name, world, m in fixtures:
        output[name] = configuration(world, m, random)
        output[name]["mapped_logits"] = relabel(world, m, random)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    report = tests()
    if not args.emit:
        same(report, json.loads(Path(__file__).with_suffix(".json").read_bytes()), "controls")
    print(json.dumps(report, indent=2, sort_keys=True))
