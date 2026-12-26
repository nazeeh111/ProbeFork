"""One shared draw sequence and seven controlled policies per fresh seed."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from experiments.binding import data
from experiments.binding.policy import encode
from experiments.binding.train import learn, save_json, source as base_sources, tensors
from experiments.merge import write_npz
from .model import MODES, make, native

HERE = Path(__file__).resolve().parent
PROTOCOL = "4a1e79549099a7d2ad83119491a127f89e8447c53011e3abd48c14df5efc1d09"
SEEDS = tuple(range(24201, 24225))
PILOT = 233
STEPS = 512
PAIRS = 32


def frozen():
    data.plan()
    data.require(data.digest(HERE / "PROTOCOL.md") == PROTOCOL, "pooling protocol drift")
    return {**{"binding/"+k: v for k, v in base_sources().items()},
            **{name: data.digest(HERE / name) for name in ("train.py", "model.py")}}


def stream(seed, weights):
    steps = 8 if seed == PILOT else STEPS
    rng = np.random.default_rng(8100000 + seed)
    rank = rng.integers(0, int(weights.sum()), (steps, PAIRS))
    indices = np.searchsorted(weights.cumsum(), rank, side="right")
    rows = rng.integers(0, 16, rank.shape)
    noise = rng.gumbel(size=(steps, 2*PAIRS, 3, 5))
    return indices, rows, noise


def design(pilot):
    return dict(protocol=PROTOCOL, sources=frozen(), seeds=[PILOT] if pilot else list(SEEDS),
                steps=8 if pilot else STEPS, parameters=540, pairs=PAIRS, pilot=pilot,
                population=data.SOURCE["strict"], torch=str(torch.__version__), numpy=np.__version__)


def check_fit(folder, seed, mode):
    key = f"{mode}-{seed}"
    rep = json.loads((folder / f"reports/{key}.json").read_bytes())
    files = {"draws": f"draws/{seed}.npz", "initial": f"fit/initial-{seed}.npz",
             "trained": f"fit/{key}.npz", "training": f"training/{key}.npz"}
    for name, rel in files.items():
        data.require(data.digest(folder / rel) == rep[name], "changed file", rel)
    data.require(rep["design"] == data.digest(folder / "design.json") and rep["seed"] == seed
                 and rep["mode"] == mode and rep["pool"] == native(mode), "identity", key)
    return rep


def fit_seed(folder, seed, weights, inputs, bits, refit):
    draw = stream(seed, weights)
    indices, row, noise = draw
    drawn = folder / f"draws/{seed}.npz"
    initial = folder / f"fit/initial-{seed}.npz"
    summary = folder / "design.json"
    if refit:
        data.require(drawn.exists() and initial.exists(), "missing run")
    write_npz(drawn, indices=indices, rows=row,
              noise_sha256=np.array(sha256(noise.tobytes()).hexdigest()))
    start = tensors(make(seed, "mean"))
    write_npz(initial, **start)
    for mode in MODES:
        key = f"{mode}-{seed}"
        report = folder / f"reports/{key}.json"
        old = check_fit(folder, seed, mode) if refit or report.exists() else None
        if old and not refit:
            print(key, "verified saved fit")
            continue
        model = make(seed, native(mode))
        params = tensors(model)
        data.require(sum(t.size for t in params.values()) == 540 and
                     all(np.array_equal(t, start[n]) for n, t in params.items()), "initial weights")
        credit = mode if mode in ("partner", "sampled") else "joint"
        t0, wall = process_time(), perf_counter()
        record = learn(model, seed, credit, inputs, bits, draw)
        cpu, elapsed = process_time()-t0, perf_counter()-wall
        data.require(json.loads(summary.read_bytes())["sources"] == frozen(), "training drift")
        fit, trace = folder / f"fit/{key}.npz", folder / f"training/{key}.npz"
        write_npz(fit, **tensors(model))
        write_npz(trace, **record)
        save_json(report, dict(mode=mode, seed=seed, pool=native(mode),
                               design=data.digest(summary), draws=data.digest(drawn),
                               initial=data.digest(initial), trained=data.digest(fit),
                               training=data.digest(trace), mean=float(record["reward"].mean()),
                               measurements=int((record["tests"] >= 0).sum())
                               if "tests" in record else None,
                               cpu=old["cpu"] if old else cpu, wall=old["wall"] if old else elapsed))
        print(key, "refit" if refit else "trained", f"{cpu:.3f}s CPU, {elapsed:.3f}s elapsed",
              flush=True)


def run(folder, seeds=None, pilot=False, refit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    expected = design(pilot)
    seeds = expected["seeds"] if seeds is None else seeds
    data.require(seeds and set(seeds) <= set(expected["seeds"]) and len(set(seeds)) == len(seeds),
                 "seed range")
    if refit:
        data.require((folder / "design.json").exists(), "no previous run")
    save_json(folder / "design.json", expected)
    pop = data.population(16)
    inputs = encode(data.project(pop.bits), "joint")
    data.require(torch.equal(inputs.second, inputs.root[..., :4]), "different follow-up inputs")
    bits = torch.from_numpy(pop.bits).long()
    for seed in seeds:
        fit_seed(folder, seed, pop.weights, inputs, bits, refit)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--pilot", action="store_true")
    cmd.add_argument("--seeds", type=int, nargs="+")
    cmd.add_argument("--refit", action="store_true")
    args = cmd.parse_args()
    run(args.folder, args.seeds, args.pilot, args.refit)
