"""Regenerate training inputs, verify acquisition paths and evaluate every paired truth."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments.curriculum import load_bank
from experiments.evaluate import eval_panel, replay
from experiments.merge import load as archive, write_npz
from experiments.partners import checked_run
from experiments.train import read_pairs, scoring
from experiments.variance import write

from .data import DATA, MODES, SPEC, load, require
from .train import BANK, SEEDS, configuration, schedule


def check_fit(folder, seed, mode, systems, steps):
    """Recover every reward, multiplier and digest directly from the recorded choices."""
    tag = f"{mode}-{seed}"
    actor, log, a = checked_run(folder / "weights" / tag, configuration(seed, mode, systems, steps))
    require(
        a["tests"].shape == (steps, 96, 4) and a["gradient"].shape == (28033,),
        "training dimensions",
    )
    require(
        np.isfinite(a["gradient"]).all() and np.linalg.norm(a["gradient"]) <= 1.0001,
        "first clipped gradient",
    )
    h1, h2 = sha256(), sha256()
    records = {r["step"]: r for r in log[1:]}
    b0 = {3: 0.5, 4: 0.5}
    shots = 0
    for k, draw in enumerate(schedule(seed, systems, steps)):
        b, ix, panels, truth, noise, perm = draw
        require(
            np.array_equal(a["indices"][k], ix) and np.array_equal(a["permutation"][k], perm),
            "schedule changed",
        )
        h1.update(bytes([b]))
        for x in draw[1:]:
            h1.update(x.tobytes())
        live = np.full(96, 65535, dtype=np.uint32)
        path = a["tests"][k]
        require(np.all(path[:, b:] == -2), "missing horizon padding")
        for actions in path[:, :b].T:
            yes = panels & live[:, None]
            choices = (yes != 0) & (yes != live[:, None])
            active = choices.any(1)
            require(
                np.all(actions[~active] == -1)
                and np.all((actions[active] >= 0) & (actions[active] < 7)),
                "invalid path length",
            )
            on = np.nonzero(active)[0]
            require(np.all(choices[on, actions[on]]), "ineffective test")
            col = panels[on, actions[on]]
            live[on] &= np.where(((col >> truth[on]) & 1) == 1, col, ~col)
            shots += len(on)
        yes = panels & live[:, None]
        r = ((yes == 0) | (yes == live[:, None])).all(1).astype(np.float32)
        require(np.array_equal(r, a["reward"][k]), "invalid reward")
        block = r.reshape(3, 16, 2)
        mate = np.empty_like(block)
        if mode == "own":
            mate.fill(1)
        elif mode == "aligned":
            mate[:] = block[:, :, ::-1]
        elif mode == "averaged":
            mate[:] = block[:, :, ::-1].mean(1, keepdims=True)
        elif mode == "shuffled":
            for j, order in enumerate(perm):
                mate[j, :, 0] = block[j, order, 1]
                mate[j, order, 1] = block[j, :, 0]
        else:
            raise ValueError("unexpected assignment")
        credits = r * mate.reshape(-1)
        advantage = credits - np.float32(b0[b])
        require(np.array_equal(advantage, a["multiplier"][k]), "credit mismatch")
        b0[b] = 0.95 * b0[b] + 0.05 * float(credits.mean())
        h2.update(path[:, :b].astype(np.int16).tobytes() + r.tobytes() + advantage.tobytes())
        if k + 1 in records:
            t = records[k + 1]
            require(
                (h1.hexdigest(), h2.hexdigest(), shots)
                == (t["exposure"], t["trace"], t["measurements"]),
                "changed training record",
            )
    stats = dict(
        policy=mode,
        seed=seed,
        steps=steps,
        episodes=steps * 96,
        padded=steps * 336,
        purchases=shots,
        verified=int(a["reward"].sum()),
        joint=int(a["reward"].reshape(-1, 2).prod(-1).sum()),
        gradient=sha256(a["gradient"].tobytes()).hexdigest(),
        exposure=h1.hexdigest(),
        history=h2.hexdigest(),
        weights=log[-1]["weights"],
        cpu=log[-1]["cpu"],
        wall=log[-1]["wall"],
    )
    return actor, stats, a["tests"][0]


def models(folder, *, smoke=False):
    bank = load_bank(BANK)
    _, systems = read_pairs(DATA / "matched.jsonl.gz")
    output = []
    table = []
    for seed in (673,) if smoke else SEEDS:
        initial = scoring("smol", seed, bank).eval()
        output.append((f"initial:{seed}", initial, "smol"))
        common = None
        per_seed = []
        for mode in MODES:
            policy, rec, tests = check_fit(folder, seed, mode, systems, 8 if smoke else 384)
            if common is None:
                common = tests.copy()
            require(np.array_equal(tests, common), "initial actions differ")
            per_seed.append(rec)
            output.append((f"{mode}:{seed}", policy, "smol"))
        require(len({r["exposure"] for r in per_seed}) == 1, "exposures differ")
        table.extend(per_seed)
        print(seed, "training records checked", flush=True)
    dest = folder / "tables"
    dest.mkdir(exist_ok=True, parents=True)
    write(table, dest / "training.csv")
    return output


def joint_witnesses(folder, cohort, b, cols):
    ref = archive(folder / "reference" / f"{cohort}-{b}.npz")
    require(np.array_equal(ref["columns"], cols), "wrong joint inputs")
    paths = ref["traces"]
    require(paths.shape == (len(cols), 2, 2, 16, b), "missing policies")
    recovered = np.empty_like(ref["wins"])
    for j in range(2):
        for k in range(2):
            end, cell, _ = replay(16, cols[:, k], paths[:, j, k])
            bits = (end == cell).astype(np.uint32)
            recovered[:, j, k] = (bits << np.arange(16)).sum(1)
    require(np.array_equal(recovered, ref["wins"]), "unattained joint certificate")
    return ref


def run(folder, *, check=False, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policies = models(folder, smoke=smoke)
    if smoke:
        return
    for cohort in SPEC:
        n, cols = load(folder, cohort)
        for b in (3, 4):
            ref = joint_witnesses(folder, cohort, b, cols)
            for k, side in enumerate(("left", "right")):
                x = cols[:, k]
                path = folder / "paths" / f"{cohort}-{b}-{side}.npz"
                if check:
                    require(path.exists(), "missing archived deployment")
                results = eval_panel(n, x, b, policies, SEEDS)
                require(
                    np.array_equal(np.bitwise_count(ref["wins"][:, 1, k]), results["q"][:, 0]),
                    "marginal optimum differs",
                )
                write_npz(path, columns=x, **results)
                print(path.name, "policies", len(results["names"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.folder, check=args.check, smoke=args.smoke)
