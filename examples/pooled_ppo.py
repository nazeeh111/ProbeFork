"""Fit MaskablePPO on instrument A. Score every hidden pair on A and B.

Use --check to re-execute the saved inference tensors. All files are
JSON or numerical NPZ arrays. No serialized Python objects are loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from probefork import PooledOracle
from probefork.pooled_gym import PooledEnv
from probefork.realize import construction, realize


class Record(gym.Wrapper):
    """Capture the interaction stream without inspecting the private cases."""

    def __init__(self, env):
        super().__init__(env)
        self.stream = []

    def action_masks(self):
        return self.env.unwrapped.action_masks()

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        if trunc or reward < 0 or (done and not info["valid"]):
            raise RuntimeError("invalid masked training trajectory")
        op = int(action)
        answer = -1 if op == self.env.unwrapped.submit else int(obs["readings"].flat[op])
        self.stream.append((op, answer, int(reward), int(done)))
        return obs, reward, done, trunc, info


def exhaustive(t, serial, model=None):
    """Batch a deterministic policy on the full 24 by 24 population.

    The actor only receives predictions, already purchased readings,
    time and masks derivable from these. The table must have distinct
    words for the fast singleton test here. The general Gym environment
    also supports ambiguous classes. Independent replay checks both.
    """
    n, m, h = t.n, t.m, 9
    if len(t.blocks) != n:
        raise ValueError("this training example needs distinct complete words")
    p = np.array(t.rows(), dtype=np.int8)
    count = n * n
    public = np.broadcast_to(p, (count, n, m)).copy()
    readings = np.full((count, 2, m), -1, dtype=np.int8)
    history = np.full((count, h), -1, dtype=np.int16)
    active = np.ones(count, dtype=bool)
    live = np.ones((count, 2, n), dtype=bool)
    # This array is private to the evaluator.
    rows = np.stack(np.unravel_index(np.arange(count), (n, n)), axis=1)
    for k in range(h):
        size = live.sum(-1, keepdims=True)
        ones = live.astype(np.int16) @ p
        valid = (ones > 0) & (ones < size)
        if serial:
            valid[:, 1] &= size[:, 0] == 1
        valid &= active[:, None, None]
        legal = np.column_stack((valid.reshape(count, -1), np.ones(count, dtype=bool)))
        if model is None:
            # Maximum binary entropy, then first device and test.
            score = np.where(valid, np.minimum(ones, size - ones) / size, -1.0)
            action = score.reshape(count, -1).argmax(-1)
            action[~active] = 2 * m
        else:
            obs = {
                "predictions": public.copy(),
                "readings": readings.copy(),
                "remaining": np.full((count, 1), h - k, dtype=np.int32),
            }
            action, _ = model.predict(obs, deterministic=True, action_masks=legal.copy())
        # Never allow padding to wrap around to the last column or a scalar
        # to broadcast. The actor has no access to the authoritative mask.
        if (
            type(action) is not np.ndarray
            or action.shape != (count,)
            or action.dtype.kind not in "iu"
            or np.any(action < 0)
            or np.any(action > 2 * m)
            or not legal[np.arange(count), action].all()
        ):
            raise ValueError("masked deployment selected an invalid reading")
        # Exhaustive batching has a fixed order. A deterministic policy must
        # agree across all hidden pairs with the same public observation.
        choices = {}
        for index in np.flatnonzero(active):
            key = readings[index].tobytes()
            if choices.setdefault(key, action[index]) != action[index]:
                raise ValueError("different actions at identical public inputs")
        history[active, k] = action[active]
        active &= action != 2 * m
        who = np.flatnonzero(active)
        d, j = np.divmod(action[who], m)
        bits = p[rows[who, d], j]
        readings[who, d, j] = bits
        live[who, d] &= p[:, j].T == bits[:, None]
        active &= ~(live.sum(-1) == 1).all(-1)
    success = (live.sum(-1) == 1).all(-1)
    spent = (readings >= 0).sum((1, 2))
    return {"actions": history, "readings": readings, "success": success, "spent": spent}


def record(path, arrays, check):
    if check:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved) != set(arrays):
                raise ValueError(f"fields changed in {path.name}")
            for name, a in arrays.items():
                if saved[name].dtype != a.dtype or not np.array_equal(saved[name], a):
                    raise ValueError(f"changed {name} in {path.name}")
    else:
        with path.open("xb") as out:
            np.savez_compressed(out, **arrays)


def snapshot(policy, path, check):
    before = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    if not check:
        record(path, {k: v.numpy() for k, v in before.items()}, False)
    with np.load(path, allow_pickle=False) as f:
        weights = {k: torch.from_numpy(f[k]) for k in f.files}
    if not all(torch.isfinite(v).all() for v in weights.values()) or not any(
        torch.count_nonzero(v) for v in weights.values()
    ):
        raise ValueError("empty or nonfinite policy checkpoint")
    if not check:
        # Ensure the simulator uses the restored checkpoint for evaluation.
        with torch.no_grad():
            for x in policy.parameters():
                x.zero_()
    policy.load_state_dict(weights, strict=True)
    if not check and not all(
        torch.equal(v.cpu(), before[k]) for k, v in policy.state_dict().items()
    ):
        raise ValueError("restored parameters differ from the fitted model")


def run(folder, serial, seed, steps, *, check=False):
    pair = realize(construction("pooled"))
    env = Record(PooledEnv(pool=[pair.left], serial=serial, informative=True))
    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        device="cpu",
        n_steps=128,
        batch_size=64,
        n_epochs=4,
        seed=seed,
        gamma=1,
        policy_kwargs={"net_arch": [64, 64]},
    )
    results = {"seed": seed, "steps": steps, "serial": serial, "arms": {}}
    for stage in ("initial", "trained"):
        if stage == "trained" and not check:
            model.learn(total_timesteps=steps)
            if model.num_timesteps != steps:
                raise RuntimeError("training length changed")
            record(
                folder / "training.npz", {"stream": np.asarray(env.stream, dtype=np.int16)}, False
            )
        snapshot(model.policy, folder / f"{stage}.npz", check)
        for arm, panel in [("A", pair.left), ("B", pair.right)]:
            t = panel.compile()
            if stage == "initial":
                opt = PooledOracle(t, serial=serial).value(2, 9) * t.n**2
                if opt.denominator != 1:
                    raise RuntimeError("invalid optimal count")
                results["arms"][arm] = {"optimal": int(opt)}
            group = results["arms"][arm]
            for key in [stage, "entropy"] if stage == "initial" else [stage]:
                arrays = exhaustive(t, serial, None if key == "entropy" else model)
                record(folder / f"{arm}-{key}.npz", arrays, check)
                solved = int(arrays["success"].sum())
                if solved > group["optimal"]:
                    raise ValueError("policy exceeded exact reference")
                group[key] = {
                    "solved": solved,
                    "cases": int(arrays["success"].size),
                    "purchases": int(arrays["spent"].sum()),
                }
    env.close()
    with np.load(folder / "training.npz", allow_pickle=False) as file:
        stream = file["stream"]
    if stream.shape != (steps, 4):
        raise ValueError("training length mismatch")
    results.update(episodes=int(stream[:, 3].sum()), successes=int(stream[:, 2].sum()))
    report = folder / "summary.json"
    if check:
        if json.loads(report.read_text()) != results:
            raise ValueError("summary mismatch")
    else:
        with report.open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.steps < 128 or args.steps % 128:
        parser.error("steps must be a positive multiple of 128")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.check:
        settings = json.loads((args.directory / "summary.json").read_text())
        args.serial, args.seed, args.steps = (settings[k] for k in ("serial", "seed", "steps"))
    else:
        args.directory.mkdir(parents=True)
    print(
        json.dumps(
            run(args.directory, args.serial, args.seed, args.steps, check=args.check), indent=2
        )
    )


if __name__ == "__main__":
    main()
