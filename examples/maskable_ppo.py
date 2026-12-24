"""A complete MaskablePPO run on the Gymnasium verdict interface."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from probefork import generate
from probefork.gym import ProbeEnv


def pool(start, size):
    return [
        p
        for seed in range(start, start + size)
        for f in [generate(seed, n=16, m=6)]
        for p in (f.left, f.right, f.control)
    ]


def trials(model, env, size):
    rows = []
    for i in range(size):
        obs, _ = env.reset(seed=90000 + i)
        path = []
        while True:
            action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            path.append(int(action))
            obs, r, term, trunc, info = env.step(action)
            if term or trunc:
                break
        rows.append({"seed": 90000 + i, "actions": path, "reward": r, **info})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("work/ppo"))
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--seed", type=int, default=37)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    tr = ProbeEnv(pool=pool(710000, 32), track="verdict")
    test = ProbeEnv(pool=pool(720000, 16), track="verdict")
    model = MaskablePPO(
        "MultiInputPolicy",
        tr,
        device="cpu",
        seed=args.seed,
        n_steps=128,
        batch_size=64,
        n_epochs=4,
        gamma=1.0,
        policy_kwargs={"net_arch": [64, 64]},
    )
    before = trials(model, test, 192)
    model.learn(total_timesteps=args.steps)
    after = trials(model, test, 192)
    ckpt = args.output / "agent"
    model.save(str(ckpt))
    # Only load the just-saved local file. SB3 archives use pickle.
    restored = MaskablePPO.load(str(ckpt), device="cpu")
    if trials(restored, test, 192) != after:
        raise ValueError("restored actions changed")
    report = {"seed": args.seed, "steps": model.num_timesteps, "before": before, "after": after}
    (args.output / "rollouts.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Steps", model.num_timesteps)
    for label in ("before", "after"):
        print(label, dict(Counter(x["reward"] for x in report[label])))
    tr.close()
    test.close()


if __name__ == "__main__":
    main()
