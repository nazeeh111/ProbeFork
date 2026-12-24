"""Enumerate neural policy-gradient moments on the four-setting experiment.

Only a terminal path table, logits, and the Gram matrix of their parameter
gradients are needed. The estimator is the average ascent direction of four
episodes before clipping. Compare QUARTET.md and docs/pairing.md.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import permutations
import json
from pathlib import Path
import time

import numpy as np

from probefork.quartet import tables
from .variance import GROUPS, STEMS, ROOT, write


def check(ok, what):
    if not ok:
        raise ValueError(what)


def close(got, target, what):
    if not np.allclose(got, target, rtol=2e-9, atol=1e-10):
        raise ValueError(what)


def chart():
    """Map an arm and its physical truth to the canonical arm and row."""
    arms = tables()
    canonical = list(arms[0].rows())
    charts = []
    for i, table in enumerate(arms):
        indices = [0, 1, 3, 2, 4] if i & 2 else list(range(5))
        rows = [
            canonical.index(tuple(x[j] ^ int(j == 0 and i & 1) for j in indices))
            for x in table.rows()
        ]
        check(sorted(rows) == list(range(16)), "row map is not a permutation")
        charts.append((np.asarray(rows), indices))
    return charts


def geometry():
    """Enumerate every terminal history once. The same history can cover several rows."""
    from .native import inputs

    arms = tables()
    lookup = chart()
    states = {}
    paths = []
    features = []
    vocab = {}
    actions = []
    history = []

    def branches(table, live, h):
        label = (h, live)
        if label not in states:
            # Test every transformed input at this reachable state.
            cols = np.asarray([x.columns for x in arms], np.uint32)
            masks = np.asarray(
                [
                    sum(1 << j for j, x in enumerate(rows) if (live >> int(x)) & 1)
                    for rows, _ in lookup
                ],
                np.uint32,
            )
            feats, ok = inputs(16, cols, h, masks)
            legal = table.splitters(live)
            check(tuple(np.flatnonzero(ok[0])) == legal, "illegal action")
            for i, (_, perm) in enumerate(lookup):
                check(np.array_equal(ok[0], ok[i, perm]), "inconsistent masks")
                check(
                    np.array_equal(feats[0, ok[0]], feats[i, perm][ok[0]]),
                    "inconsistent conditional input",
                )
            entry = []
            for j in legal:
                key = feats[0, j].tobytes()
                if key not in vocab:
                    vocab[key] = len(features)
                    features.append(feats[0, j].copy())
                entry.append(len(actions))
                actions.append((len(states), j, vocab[key]))
            states[label] = entry
        return states[label]

    def expand(live, h):
        if h == 0 or live.bit_count() == 1:
            paths.append((live, *history, *([-1] * h)))
            return
        for index in branches(arms[0], live, h):
            _, j, _ = actions[index]
            yes = arms[0].columns[j] & live
            history.append(index)
            expand(live ^ yes, h - 1)
            expand(yes, h - 1)
            history.pop()

    expand(65535, 3)
    return dict(
        features=np.stack(features),
        choices=np.array(actions),
        paths=np.array(paths),
        truth=np.stack([rows for rows, _ in lookup]),
    )


def tangent(agent, graph):
    """Differentiate each distinct logit once. Recheck selected complete paths."""
    import torch
    from torch.nn import functional as F

    model = agent.double().eval()
    params = list(model.parameters())
    check(sum(p.numel() for p in params) == 28033, "wrong parameter count")
    x = torch.from_numpy(graph["features"]).double().unsqueeze(0)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    logits = model(x, mask)[0]

    def grad(z):
        g = torch.autograd.grad(z, params, retain_graph=True)
        return torch.cat([v.reshape(-1) for v in g]).numpy()

    jac = np.stack([grad(x) for x in logits])
    kernel = jac @ jac.T
    u = logits.detach().numpy().copy()
    paths = graph["paths"]
    choices = graph["choices"]
    _, score, regularizer = path_terms(graph, u)
    errors = []
    for i in (0, len(paths) // 3, len(paths) // 2, len(paths) - 1):
        lp = h = 0.0
        for step in paths[i, 1:]:
            if step < 0:
                continue
            node = choices[step, 0]
            positions = np.flatnonzero(choices[:, 0] == node)
            # A separate network call for this node rather than the joint logit bank.
            inputs = x[:, choices[positions, 2]]
            pred = model(inputs, torch.ones(inputs.shape[:2], dtype=torch.bool))[0]
            logp = F.log_softmax(pred, dim=0)
            lp = lp + logp[np.flatnonzero(positions == step).item()]
            h = h - (logp.exp() * logp).sum()
        z = grad(0.35 * lp + 0.005 * h)
        exact = (0.35 * score[i] + regularizer[i]) @ jac
        errors.append(np.linalg.norm(z - exact) / max(np.linalg.norm(z), 1.0))
    check(max(errors) < 1e-9, "pathwise gradient check")
    return dict(logits=u, kernel=kernel, errors=np.array(errors))


def path_terms(graph, u):
    """Return p(history | truth), the score and the local entropy derivative.

    Both derivatives are in logit coordinates. For a logit vector z at a node,
    d log p_j / dz = e_j - p and dH/dz = -sum_j p_j log(p_j) d log p_j/dz.
    """
    a = graph["choices"]
    h = graph["paths"][:, 1:]
    n = len(a)
    indicators = np.eye(len(u))[a[:, 2]]
    score = np.zeros((n + 1, len(u)))
    entropy = np.zeros_like(score)
    prob = np.ones(n + 1)
    for node in np.unique(a[:, 0]):
        at = np.flatnonzero(a[:, 0] == node)
        x = u[a[at, 2]]
        x = x - x.max()
        lp = x - np.log(np.exp(x).sum())
        p = np.exp(lp)
        score[at] = indicators[at] - p @ indicators[at]
        entropy[at] = -0.005 * (p * lp) @ score[at]
        prob[at] = p
    # -1 denotes unused entries and indexes the padding row.
    return prob[h].prod(1), score[h].sum(1), entropy[h].sum(1)


def conditional(graph, u, kernel):
    """Moments on the canonical menu conditional on each of the sixteen rows."""
    prob, x, reg = path_terms(graph, u)
    leaf = graph["paths"][:, 0]
    support = (leaf >> np.arange(16)[:, None]) & 1
    weight = support * prob
    close(weight.sum(1), np.ones(16), "conditional probabilities do not sum to one")
    close(weight @ x, 0, "nonzero conditional score")
    reward = (support.sum(0) == 1).astype(float)
    baseline = float((weight @ reward).mean())
    y = reward - baseline
    xy = y[:, None] * x
    g = xy + reg

    def moment(left, right):
        return weight @ np.sum((left @ kernel) * right, axis=1)

    return {
        "baseline": baseline,
        "y": weight @ y,
        "yy": weight @ (y * y),
        "xy": weight @ xy,
        "g": weight @ g,
        "gx": moment(g, x),
        "gg": moment(g, g),
        "xx": moment(x, x),
    }


ASSIGNMENTS = tuple(p for p in permutations(range(4)) if all(i != j for i, j in enumerate(p)))


def summary(graph, u, kernel):
    """Integrate all four episodes. Only reciprocal edges contribute cross terms to C."""
    m = conditional(graph, u, kernel)
    v = m.pop("baseline")
    c = {key: value[graph["truth"]] for key, value in m.items()}

    # Compact arrays have leading indices (role, truth).
    def dot(left, right):
        return np.sum((left @ kernel) * right, axis=-1)

    gradients = c["g"]
    total = gradients.sum(0)
    mean = total.mean(0)
    a = (
        np.sum(c["gg"] - dot(gradients, gradients), axis=0).mean()
        + dot(total - mean, total - mean).mean()
    ) / 16
    check(a > 0, "degenerate reference")
    rows = {}
    for pi in ASSIGNMENTS:
        other = np.array(pi)
        symmetric = other[other] == np.arange(4)
        b = (c["gx"] * c["y"][other]).sum(0).mean() / 16
        diag = (c["xx"] * c["yy"][other]).sum(0).mean() / 16
        cross = dot(c["xy"], c["xy"][other])[symmetric].sum(0).mean() / 16
        var = a - b + 0.25 * (diag + cross)
        check(var > 0 and diag + cross > 0, "invalid variance")
        # Equality of first moments follows from the zero conditional score.
        rows[pi] = dict(
            reward=v,
            joint=v * v + (c["y"] * c["y"][other]).mean(),
            a=a,
            b=b,
            diagonal=diag,
            reciprocal=cross,
            variance=var,
            relative_change=(var - a) / a,
        )
    for pi in ASSIGNMENTS:
        back = tuple(np.argsort(pi))
        close(list(rows[pi].values()), list(rows[back].values()), "cycle reversal")
    return rows


def fit(folder, original, seeds):
    import torch
    from .evaluate import load_agents
    from .merge import write_npz
    from .provenance import validate_ledger

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    validate_ledger(original)
    graph = geometry()
    folder.mkdir(parents=True, exist_ok=True)
    save = folder / "geometry.npz"
    if not save.exists():
        write_npz(save, **graph)
    with np.load(save, allow_pickle=False) as old:
        for k, v in graph.items():
            check(np.array_equal(old[k], v), "mismatched enumeration")
    print("chart", {k: v.shape for k, v in graph.items()}, flush=True)
    for name, model, _ in load_agents(original / "weights", ["smol", "smol_standard"], seeds):
        if name.startswith("init:"):
            continue
        tic = time.process_time()
        path = folder / (name.replace(":", "-") + ".npz")
        data = tangent(model, graph)
        data["policy"] = np.asarray(name)
        if not path.exists():
            write_npz(path, **data)
        with np.load(path, allow_pickle=False) as saved:
            check(all(np.array_equal(saved[k], v) for k, v in data.items()), "rerun mismatch")
        print(name, "CPU", round(time.process_time() - tic, 3), flush=True)


def summarize(folder):
    with np.load(folder / "geometry.npz", allow_pickle=False) as raw:
        graph = dict(raw)
    check(np.array_equal(graph["truth"], np.stack([t[0] for t in chart()])), "wrong row map")
    rows = []
    series = defaultdict(list)
    for policy in GROUPS:
        for seed in STEMS:
            path = folder / f"{policy}-{seed}.npz"
            with np.load(path, allow_pickle=False) as z:
                check(z["policy"].item() == f"{policy}:{seed}", "mixed model")
                k = z["kernel"]
                check(np.max(z["errors"]) < 1e-9, "direct path discrepancy")
                close(k, k.T, "asymmetric Gram matrix")
                check(np.linalg.eigvalsh(k)[0] >= -1e-9 * np.linalg.norm(k), "indefinite kernel")
                result = summary(graph, z["logits"], k)
                err = float(np.max(z["errors"]))
            for pi, moments in result.items():
                name = f"xor{pi[0]}" if pi[pi[0]] == 0 else "cycle"
                rows.append(
                    dict(
                        policy=policy,
                        seed=seed,
                        permutation="".join(map(str, pi)),
                        group=name,
                        **moments,
                        max_error=err,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
                series[policy, seed, name].append(moments["relative_change"])
    write(rows, folder / "permutation.csv")
    detail = []
    for p in GROUPS:
        for edge in ("xor1", "xor2", "xor3", "cycle"):
            values = np.array([np.mean(series[p, s, edge]) for s in STEMS])
            signs = sum(series[p, s, "xor2"][0] * series[p, s, "xor3"][0] < 0 for s in STEMS)
            detail.append(
                dict(
                    policy=p,
                    pairing=edge,
                    seeds=len(values),
                    relative_change=values.mean(),
                    low=values.min(),
                    high=values.max(),
                    reduced=int((values < 0).sum()),
                    disjoint_reversals=int(signs),
                )
            )
    write(detail, folder / "summary.csv")
    print(json.dumps({"rows": len(rows), "seeds": len(STEMS), "models": len(GROUPS) * len(STEMS)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--original", type=Path, default=ROOT / "results")
    p.add_argument("--seeds", type=int, nargs="+", choices=STEMS)
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    if not args.tables_only:
        fit(args.folder, args.original, args.seeds or STEMS)
    if not args.seeds:
        summarize(args.folder)


if __name__ == "__main__":
    main()
