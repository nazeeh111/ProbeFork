"""Five controlled CPU training runs per seed on the size-16 census.

No performance evaluation runs in this module. Initialize the complete
three-stage policy, then use either an exact or a sampled policy gradient.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from experiments.merge import write_npz

from .data import (HERE, MODES, PAIRS, PROTOCOL, SEEDS, SOURCE, STEPS, VIEWS, digest, draws,
                   equality, plan, population, project, require)
from .policy import encode, integrate, interact, make


def source():
    return {k: digest(HERE / k) for k in ("data.py", "policy.py", "train.py")}


def save_json(file, content):
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        require(json.loads(file.read_bytes()) == content, "different saved record", file.name)
        return
    with file.open("x", encoding="utf8") as stream:
        json.dump(content, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    require(json.loads(file.read_bytes()) == content, "incomplete saved record", file.name)


def tensors(model):
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


def learn(model, seed, mode, bank, bits, draw):
    """Run a complete optimization. Keep credit and every visited path."""
    ids, row, random = draw
    require(mode in MODES and bank.root.shape[1] == 5 and bits.shape[1] == 16, "training inputs")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, foreach=False)
    steps, pairs = ids.shape
    require(pairs == PAIRS and (steps == STEPS or seed == 233), "training dimensions")
    N = 2*pairs
    indices = torch.from_numpy(np.stack([2*ids, 2*ids+1], axis=2).reshape(steps, N))
    rows = torch.from_numpy(np.repeat(row, 2, axis=1))
    rng = torch.from_numpy(random)
    sampled = mode in ("sampled", "partner")
    baseline = 0.5
    archive = dict(loss=np.empty(steps), norm=np.empty(steps), reward=np.empty((steps, N)))
    if sampled:
        archive.update(tests=np.empty((steps, N, 3), np.int8), baseline=np.empty(steps),
                       multiplier=np.empty((steps, N)))
    for t, locate in enumerate(indices):
        x = bank.take(locate)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if not sampled:
            reward = integrate(logits, x)
            loss = -reward.mean()
        else:
            truth = bits[locate, rows[t]]
            actions, reward, logp = interact(logits, x, truth, rng[t])
            multiplier = reward - baseline
            if mode == "partner":
                other = multiplier.reshape(pairs, 2).flip(1).flatten()
                multiplier = multiplier - 0.5 * other
            loss = -(logp*multiplier).mean()
            archive["baseline"][t] = baseline
            archive["tests"][t] = actions.numpy()
            archive["multiplier"][t] = multiplier.numpy()
            baseline = 0.95*baseline + 0.05*reward.mean().item()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True,
                                              foreach=False)
        if t in (0, steps-1):
            archive[f"gradient_{t}"] = torch.cat([
                p.grad.detach().flatten() for p in model.parameters()
            ]).numpy()
        optimizer.step()
        archive["loss"][t] = loss.item()
        archive["norm"][t] = norm.item()
        archive["reward"][t] = reward.detach().numpy()
    return archive


def train_config(seed, mode, steps, stream):
    return dict(
        protocol=PROTOCOL, population=SOURCE["strict"], mode=mode, seed=seed,
        view=mode if mode in VIEWS else "joint", steps=steps, pairs=PAIRS,
        script=source(), draws=digest(stream), parameters=540,
        update="exact" if mode in VIEWS else "sampled",
    )


def validate_fit(folder, seed, mode, steps):
    key = f"{mode}-{seed}"
    record = json.loads((folder / f"reports/{key}.json").read_bytes())
    want = train_config(seed, mode, steps, folder / f"draws/{seed}.npz")
    require(record["config"] == want and record["training"] == digest(folder / f"training/{key}.npz")
            and record["fit"] == digest(folder / f"fit/{key}.npz")
            and record["initial"] == digest(folder / f"fit/initial-{seed}.npz"),
            "incomplete fit or input drift", key)
    return record


def train(folder, seeds, *, refit=False, pilot=False):
    plan()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pop = population(16)
    start = process_time()
    counts = project(pop.bits)
    matches = equality(counts)
    require(matches["total"].all() and not matches["joint"].any(), "training eligibility")
    inputs = {name: encode(counts, name) for name in VIEWS}
    frozen = inputs["total"].root
    require(torch.equal(frozen[::2], frozen[1::2]), "total exposes arm")
    print("training supports and fixed triples", round(process_time()-start, 3), "CPU seconds")
    bits = torch.from_numpy(pop.bits).long()
    steps = 8 if pilot else STEPS
    require((pilot and seeds == [233]) or
            (not pilot and len(set(seeds)) == len(seeds) and set(seeds) <= set(SEEDS)),
            "seed list")
    info = dict(protocol=PROTOCOL, pilot=pilot, steps=steps, torch=str(torch.__version__),
                numpy=np.__version__, scripts=source())
    file = folder / "design.json"
    if refit:
        require(json.loads(file.read_bytes()) == info, "check code and CPU versions")
    else:
        save_json(file, info)
    for seed in seeds:
        draw = draws(seed, pop.weights, steps)
        indices, rows, noise = draw
        stream = folder / f"draws/{seed}.npz"
        initial = folder / f"fit/initial-{seed}.npz"
        if refit:
            require(stream.is_file() and initial.is_file(), "no run to compare")
        write_npz(stream, indices=indices, rows=rows,
                  noise_sha256=np.array(sha256(noise.tobytes()).hexdigest()))
        start_model = make(seed)
        require(sum(p.numel() for p in start_model.parameters()) == 540, "architecture")
        write_npz(initial, **tensors(start_model))
        for mode in MODES:
            key = f"{mode}-{seed}"
            report_file = folder / f"reports/{key}.json"
            old = validate_fit(folder, seed, mode, steps) if refit or report_file.exists() else None
            if old and not refit:
                print(key, "completed fit verified", flush=True)
                continue
            actor = make(seed)
            config = train_config(seed, mode, steps, stream)
            tic, wall = process_time(), perf_counter()
            record = learn(actor, seed, mode, inputs[config["view"]], bits, draw)
            cpu, elapsed = process_time()-tic, perf_counter()-wall
            require(config["script"] == source(), "training source changed during fit")
            fit = folder / f"fit/{key}.npz"
            trace = folder / f"training/{key}.npz"
            write_npz(fit, **tensors(actor))
            write_npz(trace, **record)
            score = record["reward"]
            summary = dict(config=config, training=digest(trace), fit=digest(fit),
                           initial=digest(initial), first=float(score[0].mean()),
                           last=float(score[-1].mean()), average=float(score.mean()),
                           measured=int((record["tests"] >= 0).sum()) if "tests" in record else None,
                           cpu=old["cpu"] if old else cpu, wall=old["wall"] if old else elapsed)
            save_json(report_file, summary)
            print(key, "verified" if refit else "fitted",
                  f"{cpu:.3f} CPU s, {elapsed:.3f} elapsed s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    if args.pilot and args.seeds:
        p.error("pilot uses seed 233")
    train(args.folder, [233] if args.pilot else args.seeds or list(SEEDS),
          refit=args.refit, pilot=args.pilot)
