"""Deterministic controls for forecasts, logits, gradients and archived training records."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import FOLDER, MODES, SEEDS, VIEWS, require
from .backprop import derivative_checks, manual, verify_first
from .literal import finite_differences, objective
from .net import cpu, create, encode, expected, predict, sample
from .numpyfit import integrated
from .optimizer import arrays, compare, manifest
from .pairlaw import joint_gradient
from .population import audit, project_counts, training
from .records import load, same, samples
from .streams import schedule


def close(a, b, label):
    require(np.allclose(a, b, atol=2.e-12, rtol=0), label)


def uniform_reference(weights, panels, metadata):
    """Cross-check the standard-library calculation against the tensor integrator."""
    reference = json.loads(Path(__file__).with_name("geometry.json").read_bytes())
    for key in ("word_order_sha256", "H_sha256"):
        require(metadata[key] == reference[key], "geometry", key)
    law = reference["uniform_informative"]
    batch = encode(panels, "joint")
    neutral = [torch.zeros(v.shape, dtype=torch.float64) for v in batch.valid]
    actual = expected(neutral, batch).numpy()
    den = law["per_arm_denominator"]
    hits = np.rint(actual*den).astype("<u4")
    close(hits / den, actual, "integrated probability outside lattice")
    require(sha256(hits.tobytes()).hexdigest() == law["per_arm_numerators_sha256"],
            "uniform count mismatch")
    w = weights.repeat(2).astype(np.int64)
    require(Fraction(int(w @ hits), den*int(w.sum())) == Fraction(law["certification"]),
            "uniform aggregate")
    p, q = [v.numpy() / v.numpy().sum(-1, keepdims=True).clip(min=1)
            for v in batch.valid[:2]]
    n1, n2 = panels.one, panels.two
    last = np.where(n2 > 1, n2, 0).sum(-1)
    middle = np.where(n1 > 1, n1, 0) + (q*last).sum(-1)
    spent = 1 + (p*middle.sum(-1)).sum(-1)/panels.n
    require(abs(np.average(spent, weights=w) - float(Fraction(law["mean_purchases"]))) < 1.e-13,
            "uniform cost mismatch")


def controlled_pair(words, width, seed):
    """Test legal histories and every derivative at separate control weights."""
    counts = project_counts(words, width)
    params = create(seed)
    values = arrays(params)
    rng = np.random.default_rng(seed)
    names = rng.integers(len(words[0]), size=len(words)//2).repeat(2)
    noise = rng.gumbel(size=(len(words), 3, width))
    paths_counted = 0
    directions = 0
    for method in MODES:
        view = method if method in VIEWS else "joint"
        bank = encode(counts, view)
        scores = predict(params, bank)
        forward, reverse = manual(values, bank)
        for x, y in zip(scores, forward, strict=True):
            close(x.detach().numpy(), y, "manual logits")
        truth = objective(words, forward, method, names, noise)
        if method in VIEWS:
            check = integrated(forward, counts.three)
            close(check.wins, truth.wins, "closed form reward")
            for a, b in zip(check.gradient, truth.gradient, strict=True):
                close(a, b, "closed form derivative")
            win = expected(scores, bank)
            loss = -win.mean()
        else:
            acts, win, logp = sample(scores, bank, torch.tensor(words, dtype=torch.int64),
                                     torch.from_numpy(names), torch.from_numpy(noise))
            credit = win-0.5
            if method == "partner":
                credit -= 0.5*credit.flip(0)
            loss = -(credit*logp).mean()
            require(np.array_equal(acts.numpy(), truth.actions), "sampled actions")
            require(np.array_equal(credit.numpy(), truth.multiplier), "advantage")
        close(win.detach().numpy(), truth.wins, "reward")
        close(loss.item(), truth.loss, "objective")
        observed = torch.autograd.grad(loss, tuple(params.values()))
        derivatives = reverse(truth.gradient)
        compact, evaluated = manual(values, bank, lookup=True)
        close(compact[2], forward[2], "compressed last scores")
        close(evaluated(truth.gradient).vector(values), derivatives.vector(values),
              "compressed last gradient")
        for name, grad in zip(params, observed, strict=True):
            close(grad.numpy(), derivatives.raw[name], "gradient " + name)
        if method == "joint":
            paths_counted = joint_gradient(words, forward)
            directions = derivative_checks(values, bank, words, rng)
    return {"paired_paths": paths_counted, "weight_directions": directions}


def literal_h(words, counts):
    """For each eligible name ask which third tests, individually, would certify it."""
    total = 0
    for t, menu in enumerate(words):
        for j in range(counts.width):
            for a in range(counts.width):
                if a == j:
                    continue
                for u in range(4):
                    b, c = divmod(u, 2)
                    cell = tuple(int(w) for w in menu if (w >> j)&1 == b and (w >> a)&1 == c)
                    h = sum(
                        all(w == z or ((w^z) >> test)&1 for z in cell)
                        for w in cell for test in range(counts.width) if test not in (j, a)
                    )
                    require(len(cell) == counts.two[t, j, b, a, c], "cell size")
                    require(h == counts.h[t, j, b, a, c], "missing witness multiplicity")
                    total += h
    return total


def change_names_and_columns(words, seed):
    """Relabel all rows, columns and polarities, then compare the mapped scores."""
    generator = np.random.default_rng(seed)
    theta = create(seed)
    m = 5
    normal = project_counts(words)
    checks = 0
    for _ in range(12):
        order = generator.permutation(m)
        bias = generator.integers(0, 2, size=m)
        trials = (normal.readings[..., order] ^ bias).astype("u1")
        mixed = generator.permuted(trials @ (1 << np.arange(m)), axis=1)
        relabeled = project_counts(mixed)
        for view in VIEWS:
            old = predict(theta, encode(normal, view))
            new = predict(theta, encode(relabeled, view))
            for depth, (before, after) in enumerate(zip(old, new, strict=True)):
                places = np.indices(tuple(after.shape), dtype=np.int64)
                mapped = [places[0]]
                for i in range(depth+1):
                    j = places[1+2*i]
                    mapped.append(order[j])
                    if i != depth:
                        mapped.append(places[2+2*i] ^ bias[j])
                close(before.detach().numpy()[tuple(mapped)], after.detach().numpy(),
                      "relabeling affected a prediction")
                checks += after.numel()
    return checks


def rejected(folder, seed, weights, words):
    """Damage one archived draw, credit assignment, gradient or action at a time."""
    draws = schedule(seed, weights, 8 if seed == 233 else 512)
    tests = []

    def reject(label, expected, f, *args):
        try:
            f(*args)
        except ValueError as failure:
            require(failure.args[0] == expected, "unexpected reason", label, failure)
            tests.append(label)
            return
        raise ValueError("corruption went undetected", label)

    src = load(folder / f"training/partner-{seed}.npz")
    samples("partner", words, draws, src)
    for name, issue, field, position, value in [
        ("repeated test", "nonseparating purchase", "tests", (0, 0, 1), src["tests"][0, 0, 0]),
        ("absent opening", "incorrect purchase count", "tests", (0, 0, 0), -1),
        ("forged success", "terminal payoff", "reward", (0, 0), 1-src["reward"][0, 0]),
        ("stale center", "moving baseline", "baseline", 1, src["baseline"][1]+0.125),
    ]:
        changed = dict(src)
        changed[field] = src[field].copy()
        changed[field][position] = value
        reject(name, issue, samples, "partner", words, draws, changed)
    own = src["reward"] - src["baseline"][:, None]
    wrong = dict(src, multiplier=own-0.5*np.roll(own, 2, axis=1))
    reject("shifted partner", "credit assignment", samples, "partner", words, draws, wrong)
    drawing = load(folder / f"draws/{seed}.npz")
    edited = dict(drawing, noise_sha256=np.array("0"*64))
    reject("wrong Gumbel digest", "draws", compare, manifest(edited), manifest(drawing), "draws")
    edited = dict(drawing, indices=drawing["indices"][:, ::-1])
    reject("permuted input stream", "draws", compare, manifest(edited), manifest(drawing), "draws")
    init = arrays(create(seed))
    swapped = dict(init, **{"cell.weight": init["cell.weight"][::-1]})
    reject("permuted checkpoint", "fit", compare, manifest(swapped), manifest(init), "fit")
    first = np.column_stack([2*draws[0][0], 2*draws[0][0]+1]).ravel()
    count = project_counts(words[first])
    batch = encode(count, "joint")
    actual = load(folder / f"training/joint-{seed}.npz")
    altered = dict(actual, gradient_0=actual["gradient_0"].copy())
    altered["gradient_0"][0] += 0.001
    reject("damaged first derivative", "explicit network derivative", verify_first, init, batch,
           altered, "joint", words[first], draws[1][0].repeat(2), draws[2][0])
    literal_h(words[first[:2]], count)
    count.h[0, 0, 0, 1, 0] ^= np.uint8(1)
    reject("wrong count in one cell", "missing witness multiplicity",
           literal_h, words[first[:2]], count)
    return tests


def run(folder, pilot=False):
    cpu()
    weights, words = training()
    census = project_counts(words)
    uniform_reference(weights, census, audit(weights, census))
    seed = 233 if pilot else SEEDS[0]
    toy = np.array([[0, 1, 2, 3, 7, 15], [0, 1, 2, 4, 6, 7]], dtype=np.uint8)
    immediate = np.array([[0, 1, 3], [0, 4, 7]], dtype=np.uint8)
    return {
        "logit_directions": finite_differences(),
        "early_stops": controlled_pair(immediate, 3, 677),
        "toy": controlled_pair(toy, 4, 679),
        "training_pair": controlled_pair(words[:2], 5, 683),
        "mapped_logits": change_names_and_columns(words[:6], 721),
        "literal_witnesses": literal_h(words[:64], census),
        "reject": rejected(folder, seed, weights, words),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--emit", action="store_true")
    opts = parser.parse_args()
    result = run(opts.folder, pilot=opts.pilot)
    if not (opts.pilot or opts.emit):
        same(result, json.loads(Path(__file__).with_name("controls.json").read_bytes()),
             "changed control")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
