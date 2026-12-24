"""Recompute the neural quartet gradients on all four physical menus.

Uses the separate context review's CPU model and feature implementation,
without importing the research sampler, native kernels or path code.
Differentiates log probabilities and entropy directly at each legal state.
The release's logit Gram matrices play no part in the integration.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.torch import load_file
import torch

from tools import check_contexts as reference
from .exact import MENUS, check

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results"
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FAMILIES = ("smol_init", "smol", "smol_standard")
LEDGER = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"
RULES = ("1032", "2301", "3210", "1230", "1302", "2031", "2310", "3012", "3201")
FIELDS = ("reward", "joint", "a", "b", "diagonal", "reciprocal", "variance", "relative_change")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def models():
    ledger = STUDY / "audit/provenance/ledger.json"
    check(digest(ledger) == LEDGER, "wrong source ledger")
    with np.load(STUDY / "models/smol-bank.npz", allow_pickle=False) as f:
        bank = {k: f[k] for k in ("gate", "base", "norm")}
    data = b"".join(v.tobytes() for v in bank.values())
    check(sha256(data).hexdigest() == (
        "90bc7ee9bb633c36fa5ad80180aa963aa41563cc3c681859fe31cf894401b352"
    ), "wrong activation bank")
    return bank, json.loads(ledger.read_text())["inputs"]


def actor(inputs, family, seed):
    bank, inventory = inputs
    model = reference.actor(seed, bank)
    if family != "smol_init":
        relative = f"weights/{family}-{seed}.safetensors"
        src = STUDY / relative
        check(digest(src) == inventory[relative], "wrong checkpoint")
        model.load_state_dict(load_file(str(src)), strict=True)
    check(sum(p.numel() for p in model.parameters()) == 28033, "wrong neural width")
    return model.eval().double()


def geometry():
    """Walk all menus independently, grouping states by their legal input arrays."""
    positions = {}
    matrices = []
    outcomes = []
    for menu in MENUS:
        terminal = []
        todo = [(65535, ())]
        while todo:
            survivor, path = todo.pop()
            if len(path) == 3 or survivor.bit_count() == 1:
                terminal.append((survivor, path))
                continue
            features = reference.features(menu, survivor, 3 - len(path))
            legal = [j for j, c in enumerate(menu) if 0 < c & survivor < survivor]
            order = sorted(legal, key=lambda j: tuple(features[j]))
            mat = features[order]
            key = mat.tobytes()
            if key not in positions:
                positions[key] = len(matrices)
                matrices.append(mat)
            for i, test in enumerate(order):
                yes = survivor & menu[test]
                child_path = (*path, (positions[key], i))
                todo.append((yes, child_path))
                todo.append((survivor - yes, child_path))
        outcomes.append(terminal)
    check(len({len(x) for x in outcomes}) == 1, "different-size path spaces")
    return matrices, outcomes


def differentiate(model, expression):
    gradients = torch.autograd.grad(expression, list(model.parameters()), retain_graph=True)
    return np.concatenate([x.numpy().flatten() for x in gradients])


def scores(model, state):
    valid = np.ones((1, len(state)), dtype=bool)
    x = torch.tensor(state[None], dtype=torch.float64)
    return reference.logits(model, x, valid)[0]


def audit_kernel(model, nodes):
    """Differentiate each score for a separate direct check of the archived kernel."""
    points = np.unique(np.vstack(nodes), axis=0)
    z = scores(model, points)
    matrix = np.stack([differentiate(model, t) for t in z])
    return points, z.detach().numpy(), matrix @ matrix.T


def transitions(model, matrices):
    result = {}
    for node, f in enumerate(matrices):
        log = torch.log_softmax(scores(model, f), dim=0)
        p = log.exp()
        entropy = differentiate(model, -0.005 * (p * log).sum())
        for j, action in enumerate(log):
            result[node, j] = (p[j].item(), differentiate(model, action), entropy)
    return result


def rewards(paths, gradient):
    masks = np.array([code for code, _ in paths])
    chance = np.array([np.prod([gradient[key][0] for key in path]) for _, path in paths])
    outcome = (masks & (masks - 1) == 0).astype(float)
    weights = np.where((masks >> np.arange(16)[:, None]) & 1, chance, 0.0)
    check(np.max(np.abs(weights.sum(1) - 1)) < 1e-12, "incorrect path mass")
    return weights, outcome


def conditional(paths, gradient, b):
    """Use full 28,033-dimensional action and entropy gradients on each path."""
    prob, r = rewards(paths, gradient)
    w = np.empty((len(paths), 28033), dtype=np.float64)
    g = np.empty_like(w)
    y = r - b
    for t, (_, path) in enumerate(paths):
        data = [gradient[k] for k in path]
        w[t] = sum(v[1] for v in data)
        g[t] = y[t] * w[t] + sum(v[2] for v in data)
    check(np.max(np.abs(prob @ w)) < 2e-8, "biased conditional score")
    mean = prob @ g
    dy = (prob * y) @ w
    mu = prob @ y

    def dot(x, z):
        return np.einsum("ij,ij->i", x, z)

    return (
        mean,
        prob @ dot(g, g) - dot(mean, mean),
        prob @ dot(w, w),
        prob @ dot(w, g),
        mu,
        prob @ (y * y) - mu * mu,
        dy,
    )


def integrate(model, graph):
    """Orthogonal expansion over independent arm policies conditional on each row."""
    nodes, outcomes = graph
    grad = transitions(model, nodes)
    prob, reward = rewards(outcomes[0], grad)
    baseline = (prob @ reward).mean()
    parts = [conditional(paths, grad, baseline) for paths in outcomes]
    mean, v, q, h, location, spread, response = (np.array(k) for k in zip(*parts, strict=True))
    check(np.max(np.abs(location.mean(1))) < 1e-12, "unequal expected return")
    avg = np.mean(mean, axis=0)
    hidden = np.var(avg, axis=0).sum()
    reference_trace = hidden + v.mean() / 4
    changes = {}
    for pi in permutations(range(4)):
        if any(i == j for i, j in enumerate(pi)):
            continue
        code = "".join(map(str, pi))
        # The residual action term X_i (Y_j - E[Y_j]) is orthogonal
        # to all single-episode terms. Reciprocal edges need one cross term.
        linear = residual = cross = slope = diag = joint = 0.0
        for i, j in enumerate(pi):
            m = location[j]
            linear += (v[i] - m * h[i] + 0.25 * m**2 * q[i]).mean()
            residual += (q[i] * spread[j]).mean()
            if j > i and pi[j] == i:
                cross += 2 * (response[i] * response[j]).sum(1).mean()
            slope += (m * h[i]).mean()
            diag += (q[i] * (spread[j] + m**2)).mean()
            joint += ((location[i] + baseline) * (location[j] + baseline)).mean()
        total = hidden + (linear + 0.25 * (residual + cross)) / 16
        changes[code] = [
            baseline,
            joint / 4,
            reference_trace,
            slope / 16,
            diag / 16,
            cross / 16,
            total,
            total / reference_trace - 1,
        ]
    check(set(changes) == set(RULES), "bad assignment set")
    points, u, k = audit_kernel(model, nodes)
    return dict(
        features=points,
        logits=u,
        kernel=k,
        moments=np.array([changes[key] for key in RULES]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="fresh or trusted local replay directory")
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = p.parse_args()
    reference.load_numeric(strict=True)
    sources = models()
    graph = geometry()
    args.cache.mkdir(parents=True, exist_ok=True)
    build = digest(Path(__file__))
    module = digest(Path(reference.__file__))
    print("states", len(graph[0]), "paths per role", len(graph[1][0]), file=sys.stderr)
    for seed in args.seeds:
        for family in FAMILIES:
            name = f"{family}-{seed}"
            path = args.cache / f"{name}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    check(
                        saved["model"].item() == name and saved["ledger"].item() == LEDGER
                        and saved["code"].item() == build and saved["features_impl"].item() == module,
                        "cache drift",
                    )
                print("reuse", name, flush=True)
                continue
            start = time.process_time()
            model = actor(sources, family, seed)
            data = integrate(model, graph)
            check(np.isfinite(data["moments"]).all(), "nonfinite replay")
            with path.open("xb") as f:
                np.savez_compressed(
                    f, **data, ledger=LEDGER, model=name, code=build, features_impl=module
                )
            print(
                name, "CPU", round(time.process_time() - start, 2), "disjoint",
                data["moments"][1:3, -1].tolist(), flush=True,
            )


if __name__ == "__main__":
    main()
