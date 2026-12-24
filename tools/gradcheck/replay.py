"""Rebuild the variance draws from the published CPU model and simulator.

This program uses the original neural module and native features. It does not
call the training sampler, actor loop, gradient code or the production checker.
All three coefficient-specific losses are differentiated on every minibatch.
The two additional gradients of just the controls test reconstruction error.
"""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
import torch

from experiments.native import inputs
from experiments.smol import Bank, SmolPolicy

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results"
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FAMILIES = ("smol", "smol_init", "smol_standard")
LEDGER = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load():
    ledger = STUDY / "audit/provenance/ledger.json"
    check(digest(ledger) == LEDGER, "wrong source ledger")
    audit = json.loads(ledger.read_text())
    for source in ("smol.py", "native.py", "kernels.cpp", "run.json"):
        check(digest(ROOT / "experiments" / source) == audit["sources"][source], source)
    data = "datasets/matched.jsonl.gz"
    check(digest(STUDY / data) == audit["inputs"][data], data)
    pairs = []
    with gzip.open(STUDY / data, "rt") as stream:
        for i, line in enumerate(stream):
            record = json.loads(line)
            check(record["n"] == 16 and record["id"] == f"matched-{i:05}", record["id"])
            pairs.append([record["columns"][arm] for arm in ("left", "right")])
    panels = np.array(pairs, dtype=np.uint32)
    check(panels.shape == (1536, 2, 7), "wrong training data")
    with np.load(STUDY / "models/smol-bank.npz", allow_pickle=False) as v:
        bank = Bank(*(torch.from_numpy(v[name]) for name in Bank._fields))
    return panels, bank, audit["inputs"]


def restore(family, seed, catalog):
    panels, bank, files = catalog
    mode = "smol" if family == "smol_init" else family
    path = f"weights/{mode}-{seed}"
    for suffix in (".safetensors", ".jsonl"):
        filename = path + suffix
        check(digest(STUDY / filename) == files[filename], filename)
    with (STUDY / (path + ".jsonl")).open() as stream:
        cfg = json.loads(next(stream))["config"]
    check(
        cfg["mode"] == mode
        and cfg["seed"] == seed
        and cfg["tables"] == sha256(panels.tobytes()).hexdigest()
        and cfg["bank"] == sha256(b"".join(t.numpy().tobytes() for t in bank)).hexdigest(),
        path,
    )
    torch.manual_seed(seed)
    actor = SmolPolicy(34, bank)
    if family != "smol_init":
        actor.load_state_dict(load_file(str(STUDY / (path + ".safetensors"))), strict=True)
    check(sum(t.numel() for t in actor.parameters()) == 28033, "parameter count")
    return actor.eval()


def trials(panels, horizon, calibration):
    """Independent implementation of the public random stream contract."""
    seed = 934503 + horizon + (67001000 if calibration else 67002000)
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(16 if calibration else 128):
        designs = rng.integers(1536, size=48)
        columns = panels[designs].reshape(96, 7)
        rows = np.repeat(rng.integers(16, size=48, dtype=np.uint32), 2)
        noise = rng.gumbel(size=(horizon, 96, 7)).astype(np.float32)
        shift = rng.integers(1, 48)
        matched = np.arange(96).reshape(48, 2)[:, ::-1]
        shuffled = np.roll(matched, -shift, axis=0)
        yield designs, columns, rows, noise, matched.flatten(), shuffled.flatten()


def trajectories(actor, columns, rows, noise):
    """Form exact consistency masks for every test before making purchases."""
    labels = 1 << rows
    columns_yes = (columns & labels[:, None]) != 0
    consistent = np.where(columns_yes, columns, 65535 - columns)
    target = np.bitwise_and.reduce(consistent, axis=1)
    state = np.full(96, 65535, dtype=np.uint32)
    bought = np.zeros((96, len(noise)), dtype=np.int16)
    logp = torch.zeros(96)
    entropy = torch.zeros(96)
    for depth, eps in enumerate(noise):
        features, legal = inputs(16, columns, len(noise) - depth, state)
        splitting = (consistent & state[:, None]) != state[:, None]
        check(np.array_equal(legal, splitting), "invalid feature mask")
        done = state == target
        legal[done, 0] = True
        logits = actor(torch.from_numpy(features), torch.from_numpy(legal))
        scores = logits.detach().numpy() + eps
        actions = np.argmax(scores, axis=-1)
        check(legal[np.arange(96), actions].all(), "illegal action")
        logdist = logits.log_softmax(-1)
        logp = logp + logdist[np.arange(96), actions]
        entropy = entropy - (logdist * logdist.exp()).sum(-1)
        state &= consistent[np.arange(96), actions]
        bought[:, depth] = np.where(done, -1, actions)
    rewards = (state == target).astype(np.float32)
    return bought, rewards, logp, entropy


def derivatives(actor, logp, entropy, centered, mates):
    """Use ordinary backward passes on the three losses and both controls."""
    def flatten(signal, include_entropy):
        actor.zero_grad(set_to_none=True)
        value = signal * logp
        if include_entropy:
            value = value + 0.005 * entropy
        (-value.sum() / 96).backward(retain_graph=True)
        return torch.nn.utils.parameters_to_vector(
            [p.grad for p in actor.parameters()]
        ).double().numpy()

    plain = flatten(centered, True)
    controls = [flatten(centered[m], False) for m in mates]
    adjusted = [flatten(centered - 0.5 * centered[m], True) for m in mates]
    return np.stack((plain, *controls, *adjusted))


def replay(actor, family, horizon, panels):
    pilot = []
    if family != "smol_init":
        with torch.no_grad():
            for _, cols, rows, noise, *_ in trials(panels, horizon, True):
                pilot.append(int(trajectories(actor, cols, rows, noise)[1].sum()))
    baseline = sum(pilot) / 1536 if pilot else 0.5
    trace_ids, quadratic, scores, consistency = [], [], [], []
    for i, (ix, cols, rows, noise, matched, shuffled) in enumerate(trials(panels, horizon, False)):
        moves, won, logp, entropy = trajectories(actor, cols, rows, noise)
        hasher = sha256()
        for arr in (ix, rows, noise, shuffled, moves, won):
            hasher.update(arr.tobytes())
        trace_ids.append(hasher.hexdigest())
        advantage = torch.from_numpy(won) - baseline
        grads = derivatives(actor, logp, entropy, advantage, (matched, shuffled))
        reconstructed = grads[0] - 0.5 * grads[1:3]
        disagreement = np.linalg.norm(grads[3:] - reconstructed, axis=1)
        consistency.append(disagreement / np.maximum(1e-12, np.linalg.norm(grads[3:], axis=1)))
        norms = np.linalg.norm(grads, axis=1)
        scores.append([
            won.mean(),
            norms[0],
            (advantage * advantage[matched]).mean().item(),
            np.linalg.norm(reconstructed[0]),
            (advantage * advantage[shuffled]).mean().item(),
            np.linalg.norm(reconstructed[1]),
            norms[3],
            norms[4],
        ])
        if i % 2:
            difference = previous - grads
            quadratic.append(np.einsum("ia,ja->ij", difference, difference) / 2)
        else:
            previous = grads
    check(np.max(consistency) < 1e-4, "loss/backprop mismatch")
    return dict(
        traces=np.array(trace_ids),
        gram=np.array(quadratic),
        metrics=np.array(scores),
        pilot=np.array(pilot, dtype=np.int32),
        baseline=np.float64(baseline),
        errors=np.array(consistency),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="new or trusted local replay directory")
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs_and_models = load()
    args.cache.mkdir(parents=True, exist_ok=True)
    build = digest(Path(__file__))
    for seed in args.seeds:
        for family in FAMILIES:
            actor = restore(family, seed, inputs_and_models)
            for h in (3, 4):
                key = f"{family}-{seed}-{h}"
                target = args.cache / f"{key}.npz"
                if target.exists():
                    with np.load(target, allow_pickle=False) as cache:
                        check(
                            cache["id"].item() == key and cache["code"].item() == build
                            and cache["ledger"].item() == LEDGER and len(cache["gram"]) == 64,
                            f"cache drift at {key}",
                        )
                    print("Reuse cached panel", key, flush=True)
                    continue
                started, cpu = time.monotonic(), time.process_time()
                panel = replay(actor, family, h, inputs_and_models[0])
                with target.open("xb") as f:
                    np.savez_compressed(f, id=key, code=build, ledger=LEDGER, **panel)
                print(
                    key, "worst reconstruction error", panel["errors"].max(),
                    "CPU", round(time.process_time() - cpu, 2),
                    "elapsed", round(time.monotonic() - started, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
