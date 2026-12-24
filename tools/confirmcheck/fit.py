"""Replay partner-credit training with independent support sets and actor equations."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from tools import check_census as census
from tools import check_contexts as checks
from tools.strictcheck import population, records, refit
from tools.strictcheck.population import ROOT, arrays, digest, require

from . import streams
from .streams import FOLDER, MODES, PROTOCOL, SEEDS

TRAINER = "d015fbd2cd989b807a7bf5474291fdfb0ce0409e15f230c273bdf5c64c1a5ec2"
SOURCES = {**population.SOURCES, "confirmation/train.py": TRAINER}


def inputs():
    """Pin every optimizer dependency used by an optional local cache."""
    streams.plan()
    require(digest(ROOT / "experiments/confirmation/train.py") == TRAINER, "trainer changed")
    checks.load_numeric(strict=True)
    bank = records.bank()
    data, words = population.training_population(population.FOLDER)
    h = sha256()
    for key in ("strict", "replaced", "weights", "support"):
        h.update(data[key].tobytes())
    modules = (
        __file__,
        *(m.__file__ for m in (streams, population, records, refit, census, checks)),
    )
    build = {
        "programs": {str(Path(p).resolve().relative_to(ROOT)): digest(Path(p)) for p in modules},
        "sources": SOURCES,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "bank": checks.BANK_HASH,
        "census": population.RECORDED,
        "protocol": PROTOCOL,
        "population": h.hexdigest(),
        "population_file": digest(population.FOLDER / "population.npz"),
    }
    return build, data, words, bank


def read(stem, seed, mode, steps, build, bank):
    config = {
        "study": "confirmation",
        "protocol": PROTOCOL,
        "parent": population.PROTOCOL,
        "seed": seed,
        "mode": mode,
        "steps": steps,
        "stream": 83000000,
        "offset_stream": 91000000,
        "alpha": 0.0 if mode == "together" else 0.5,
        "batch": 96,
        "n": 16,
        "m": 5,
        "budget": 3,
        "lr": 0.005,
        "cap": 1.0,
        "entropy": 0.005,
        "bank": build["bank"],
        "population": build["population"],
        "sources": SOURCES,
    }
    log, file, weights = [stem.with_suffix(t) for t in (".jsonl", ".npz", ".safetensors")]
    pins = {path.name: digest(path) for path in (log, file, weights)}
    cfg, state = checks.load_weights(weights, bank)
    history = [checks.decode(line) for line in log.read_bytes().splitlines()]
    require(history[0] == {"config": config} and cfg == config, f"{stem.name} configuration")
    logs = history[1:]
    require(
        logs[-1]["archive"] == pins[file.name] and logs[-1]["weights"] == pins[weights.name],
        "archive digest",
    )
    require(
        [r["step"] for r in logs] == [1, *range(32, steps, 32), steps],
        "missing training window",
    )
    for name in ("cpu", "wall"):
        times = [0, *(r[name] for r in logs)]
        require(all(isfinite(b) and b >= a for a, b in pairwise(times)), "invalid times")
    obs = arrays(
        file,
        {
            "ids": ((steps, 96), "u4"),
            "tests": ((steps, 96, 3), "i1"),
            "reward": ((steps, 96), "u1"),
            "multiplier": ((steps, 96), "f4"),
            "gradient": ((28033,), "f4"),
        },
    )
    return obs, {r["step"]: r for r in logs}, state, pins


def partners(mode, shifts):
    if mode == "rotated":
        return streams.rotations(shifts)
    require(mode in {"paired", "together"}, "unknown assignment")
    return np.tile(np.arange(96) ^ 1, (len(shifts), 1))


def evidence(mode, obs, logs, public, draws, hashes, shifts):
    """Apply each recorded test to the possible set, then rebuild all credit and trace fields."""
    ids, _, _, _ = draws
    require(np.array_equal(ids, obs["ids"]), "bad exposure order")
    live, hidden, order = public
    truth = np.uint32(1) << hidden
    require((np.bitwise_count(live) == 16).all(), "wrong library size")
    for actions in obs["tests"].transpose(2, 0, 1):
        done = live == truth
        require(
            np.all(np.where(done, actions == -1, (0 <= actions) & (actions < 5))),
            "inactive or out-of-range test",
        )
        axis = np.take_along_axis(order, np.maximum(actions, 0)[..., None], axis=2)[..., 0]
        yes = live & records.COLUMNS[axis]
        require(np.all(done | ((yes != 0) & (yes != live))), "uninformative test")
        live = np.where((yes & truth) != 0, yes, live ^ yes)
    require(np.array_equal(live == truth, obs["reward"]), "incorrect identification")
    matches = partners(mode, shifts)
    baseline = 0.5
    steps, used, window = len(ids), 0, 0
    trace = sha256()
    for t, reward in enumerate(obs["reward"].astype("f4")):
        center = reward - baseline
        expected = center if mode == "together" else center - 0.5 * center[matches[t]]
        require(np.array_equal(expected, obs["multiplier"][t]), f"wrong {mode} credit at {t + 1}")
        baseline = 0.95 * baseline + 0.05 * float(reward.mean())
        used += int(np.count_nonzero(obs["tests"][t] != -1))
        for name in ("tests", "reward", "multiplier"):
            trace.update(obs[name][t].tobytes())
        window += 1
        if (r := logs.get(t + 1)) is not None:
            require(
                r["episodes"] == (t + 1) * 96
                and r["measurements"] == used
                and r["window"] == window
                and r["trace"] == trace.hexdigest()
                and r["exposure"] == hashes[t],
                f"wrong {mode} log at {t + 1}",
            )
            window = 0
    return {
        "steps": steps,
        "episodes": ids.size,
        "measurements": used,
        "successes": int(obs["reward"].sum()),
        "exposure": hashes[-1],
        "trace": trace.hexdigest(),
        "gradient": sha256(obs["gradient"].tobytes()).hexdigest(),
        "first_tests": sha256(obs["tests"][0].tobytes()).hexdigest(),
    }


def repeat(seed, mode, bank, public, draws, shifts, obs, logs, state):
    net = checks.actor(seed, bank)
    params = list(net.parameters())
    require(sum(p.numel() for p in params) == 28033, "wrong number of parameters")
    optimizer = torch.optim.Adam(params, lr=0.005)
    other = torch.from_numpy(partners(mode, shifts))
    baseline, history = 0.5, []
    for t, noise in enumerate(draws[-1]):
        where = f"{mode}-{seed} update {t + 1}"
        batch = tuple(field[t] for field in public)
        moves, r, lp, ent = refit.episodes(net, batch, noise, False)
        require(np.array_equal(moves, obs["tests"][t]), where + " action")
        require(np.array_equal(r.numpy(), obs["reward"][t]), where + " reward")
        advantage = r - baseline
        sibling = advantage[other[t]]
        weight = advantage if mode == "together" else advantage - 0.5 * sibling
        require(np.array_equal(weight.numpy(), obs["multiplier"][t]), where + " credit")
        net.zero_grad(set_to_none=True)
        loss = -(weight * lp + 0.005 * ent).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not t:
            grad = torch.nn.utils.parameters_to_vector([p.grad for p in params]).numpy()
            require(np.array_equal(grad, obs["gradient"]), where + " clipped gradient")
        optimizer.step()
        average = r.mean().item()
        baseline = 0.95 * baseline + 0.05 * average
        history.append(
            (
                average,
                weight.square().mean().item(),
                (advantage * sibling).mean().item(),
                ent.mean().item(),
                loss.item(),
                norm.item(),
                float(norm > 1),
            )
        )
        if t + 1 in logs:
            expected = [logs[t + 1][k] for k in refit.METRICS]
            require(np.array_equal(np.mean(history, 0), expected), where + " learning curve")
            history.clear()
    require(
        all(np.array_equal(t.numpy(), state[k]) for k, t in net.state_dict().items()),
        f"final parameters differ for {mode}-{seed}",
    )


def historical(seed, mode, data, bank, obs, logs, state):
    old, previous, saved, _ = records.read(population.FOLDER, seed, mode, 384, data, bank)
    require(all(np.array_equal(old[k], v) for k, v in obs.items()), "previous trajectory")
    require(all(np.array_equal(saved[k], v) for k, v in state.items()), "previous weights")
    for i, row in logs.items():
        exempt = {"cpu", "wall", "weights", "archive"}
        require(
            row.keys() == previous[i].keys()
            and all(row[k] == previous[i][k] for k in row.keys() - exempt),
            "previous learning curve",
        )


def one_seed(folder, seed, context, cache=None, modes=MODES):
    build, data, words, bank = context
    steps = 8 if seed == 907 else 384
    path = folder / "draws" / f"{seed}.npz"
    rng, shifts = streams.regenerate(path, seed, data["weights"], steps)
    draws, public, exposure = streams.exposure(data, words, rng)
    runs = []
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        key = f"{mode}-{seed}"
        stem = folder / "weights" / key
        obs, logs, state, pins = read(stem, seed, mode, steps, build, bank)
        pins[path.name] = digest(path)
        metrics = evidence(mode, obs, logs, public, draws, exposure, shifts)
        run = {"seed": seed, "mode": mode, "inputs": pins, **metrics}
        if seed == 1009:
            historical(seed, mode, data, bank, obs, logs, state)
        receipt = {"build": build, "run": run}
        target = None if cache is None else cache / f"{key}.json"
        if target is not None and target.exists():
            require(checks.decode(target.read_bytes()) == receipt, f"stale local receipt {key}")
        else:
            start = monotonic()
            repeat(seed, mode, bank, public, draws, shifts, obs, logs, state)
            if target is not None:
                with target.open("x", encoding="utf8") as stream:
                    print(json.dumps(receipt, sort_keys=True), file=stream)
            print(f"{key} verified in {monotonic() - start:.2f} s", file=sys.stderr, flush=True)
        runs.append(run)
    for field in ("exposure", "first_tests"):
        require(len({r[field] for r in runs}) == 1, f"mismatched {field} at seed {seed}")
    return runs


def summarize(build, runs, seeds=SEEDS, modes=MODES):
    roster = [(s, m) for s in seeds for m in modes]
    require(
        [(r["seed"], r["mode"]) for r in runs] == roster, "incomplete or misordered replication"
    )
    return {
        "build": build,
        "runs": runs,
        "totals": {
            k: sum(r[k] for r in runs) for k in ("steps", "episodes", "measurements", "successes")
        },
    }


def replay(folder, cache=None, seeds=SEEDS, modes=MODES):
    context = inputs()
    runs = []
    for seed in seeds:
        runs.extend(one_seed(folder, seed, context, cache, modes))
    return summarize(context[0], runs, seeds, modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    parser.add_argument("--cache", type=Path, help="trust only your own completed optimizer runs")
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--pilot", action="store_true", help="verify a separate eight-update pilot")
    case.add_argument("--history", action="store_true", help="compare both earlier seed-1009 runs")
    args = parser.parse_args()
    seeds = (907,) if args.pilot else (1009,) if args.history else SEEDS
    modes = MODES[:2] if args.history else MODES
    result = replay(args.folder, args.cache, seeds, modes)
    print(json.dumps(result, sort_keys=True, indent=2))
