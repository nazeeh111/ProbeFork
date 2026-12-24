"""Check every issued training action and deploy on every census priority order."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments import census
from experiments.curriculum import load_bank
from experiments.merge import load, write_npz
from experiments.partners import checked_run
from experiments.train import scoring
from experiments.variance import write

from .data import BANK, HOME, MODES, SEEDS, arrange, population, require, schedule
from .train import configuration

CENSUS = HOME / "results" / "census"


def identical(saved, actual):
    return set(saved) == set(actual) and all(
        saved[k].dtype == v.dtype and np.array_equal(saved[k], v) for k, v in actual.items()
    )


def outcome(cols, rows, actions):
    """Replay every episode using only the offered columns, chosen case and history."""
    require(cols.shape == (*rows.shape, 5) and actions.shape == (*rows.shape, 3), "array shape")
    live = np.full(rows.shape, 65535, np.uint32)
    for a in actions.transpose(2, 0, 1):
        active = np.bitwise_count(live) > 1
        require(((a >= -1) & (a < 5)).all() and np.array_equal(active, a >= 0), "illegal stopping")
        col = np.take_along_axis(cols, np.maximum(a, 0)[..., None], axis=2)[..., 0]
        cut = live & col
        require(np.all(((cut != 0) & (cut != live)) | ~active), "uninformative action")
        live = np.where(active, np.where((col >> rows) & 1, cut, live ^ cut), live)
    require(np.all((live >> rows) & 1), "lost true case")
    return np.bitwise_count(live) == 1


def verify_records(folder, seed, mode, steps, data, draw):
    spec = configuration(seed, mode, steps, data)
    path = folder / "weights" / f"{mode}-{seed}"
    agent, history, rec = checked_run(path, spec)
    ids, cols, rows, noise = arrange(data, draw, mode)
    require(np.array_equal(rec["ids"], ids), "draw order changed")
    tests = rec["tests"]
    wins = outcome(cols, rows, tests)
    require(np.array_equal(wins, rec["reward"]), "different rewards")
    require(rec["gradient"].shape == (28033,) and np.isfinite(rec["gradient"]).all(), "gradient")
    base = 0.5
    exposure, trace = sha256(), sha256()
    logs = {e["step"]: e for e in history[1:]}
    for k in range(steps):
        for field in (ids, cols, rows, noise):
            exposure.update(field[k].tobytes())
        centered = wins[k].astype(np.float32) - np.float32(base)
        scale = centered - np.float32(spec["alpha"]) * centered[np.arange(96) ^ 1]
        require(np.array_equal(scale, rec["multiplier"][k]), "wrong policy multiplier")
        base = 0.95 * base + 0.05 * float(wins[k].mean(dtype=np.float32))
        for field in ("tests", "reward", "multiplier"):
            trace.update(rec[field][k].tobytes())
        if k + 1 in logs:
            require(
                logs[k + 1]["trace"] == trace.hexdigest()
                and logs[k + 1]["exposure"] == exposure.hexdigest(),
                "window digest",
            )
    used = int((tests >= 0).sum())
    require(used == history[-1]["measurements"], "measurement count")
    # Return each draw, including its noise, to the original position.
    idx = np.argsort(ids.ravel())
    require(np.array_equal(ids.ravel()[idx], np.arange(steps * 96)), "draw multiplicity")
    bag = sha256()
    for a in (cols, rows, noise.transpose(0, 2, 1, 3)):
        bag.update(a.reshape(steps * 96, -1)[idx].tobytes())
    last = history[-1]
    audit = dict(
        method=mode,
        seed=seed,
        steps=steps,
        episodes=int(wins.size),
        padded=int(tests.size),
        measured=used,
        solved=int(wins.sum()),
        exposure=exposure.hexdigest(),
        multiset=bag.hexdigest(),
        history=trace.hexdigest(),
        gradient=sha256(rec["gradient"].tobytes()).hexdigest(),
        weights=last["weights"],
        cpu=last["cpu"],
        wall=last["wall"],
    )
    return agent, audit, tests[0]


def checkpoints(folder, smoke=False):
    data = population()
    require(identical(load(folder / "population.npz"), data), "population changed")
    bank = load_bank(BANK)
    logs = []
    agents = []
    steps = 8 if smoke else 384
    for seed in (907,) if smoke else SEEDS:
        draw = schedule(seed, data["weights"], steps)
        require(identical(load(folder / "draws" / f"{seed}.npz"), draw), "random inputs differ")
        agents.append((f"initial:{seed}", scoring("smol", seed, bank).eval()))
        checks = {}
        first = {}
        for mode in MODES:
            policy, check, choices = verify_records(folder, seed, mode, steps, data, draw)
            agents.append((f"{mode}:{seed}", policy.eval()))
            first[mode] = choices
            checks[mode] = check
            logs.append(check)
        require(
            len({checks[m]["exposure"] for m in ("paired", "restricted", "together")}) == 1,
            "mismatched schedules",
        )
        require(
            checks["apart"]["exposure"] != checks["together"]["exposure"], "batch order unchanged"
        )
        require(
            len({checks[m]["multiset"] for m in MODES if m != "replaced"}) == 1,
            "unpaired draws changed",
        )
        require(np.array_equal(first["paired"], first["together"]), "different first actions")
        print(seed, "episodes, credit and exposure verified", flush=True)
    if not smoke:
        out = folder / "tables"
        out.mkdir(parents=True, exist_ok=True)
        write(logs, out / "training.csv")
    return agents


def logits(agents, bank):
    x = torch.from_numpy(bank.copy())[:, None, :]
    mask = torch.ones((len(bank), 1), dtype=torch.bool)
    with torch.no_grad():
        values = np.stack(
            [
                torch.cat(
                    [
                        policy(x[s : s + 2048], mask[s : s + 2048])[:, 0]
                        for s in range(0, len(x), 2048)
                    ]
                ).numpy()
                for _, policy in agents
            ]
        )
    require(np.isfinite(values).all(), "nonfinite policy scores")
    return dict(bank=bank, logits=values, names=np.array([name for name, _ in agents]))


def run(folder, *, check=False, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    agents = checkpoints(folder, smoke)
    if smoke:
        return
    dest = folder / "deploy"
    with np.load(CENSUS / "logits.npz", allow_pickle=False) as f:
        scores = logits(agents, f["bank"])
    if check:
        require((dest / "logits.npz").is_file(), "missing scores")
    write_npz(dest / "logits.npz", **scores)
    # The census uses smol_summary to denote the restricted feature map.
    names = np.array([n.replace("restricted:", "smol_summary:") for n in scores["names"]])
    for n in census.COUNT:
        with np.load(CENSUS / f"rows{n}.npz", allow_pickle=False) as f:
            graph = {key: f[key] for key in ("features", "nodes", "last", "q")}
        out = census.deployments(graph, dict(scores, names=names))
        path = dest / f"rows{n}.npz"
        if check:
            require(path.is_file(), "missing deployment")
        write_npz(
            path,
            events=out["events"],
            ties=out["ties"],
            names=np.array(["entropy", "last", *scores["names"]]),
        )
        print(n, "rows", len(graph["q"]), "menus, 120 orders replayed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.folder, check=args.check, smoke=args.smoke)
