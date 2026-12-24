"""Run a published joint policy through ProbeFork-Submit-v0's full action space."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from probefork import Observation, Table

from .demo import RELEASE, apparatus
from .portable import DEPLOYMENTS, JointPolicy


class SubmitPolicy:
    """A stateless deterministic predictor for single or batched public observations.

    This adapter targets the noiseless full-submission track, including the
    Stable-Baselines3 evaluation interface. It never inspects the environment.
    """

    def __init__(self, actor: JointPolicy):
        self.actor = actor

    def action(self, observation):
        predictions = np.asarray(observation["predictions"])
        readings = np.asarray(observation["readings"])
        remaining = np.asarray(observation["remaining"])
        if (
            predictions.ndim != 2
            or predictions.dtype.kind not in "biu"
            or readings.shape != (predictions.shape[1],)
            or readings.dtype.kind != "i"
            or remaining.shape != (1,)
            or remaining.dtype.kind not in "iu"
            or int(remaining[0]) < 0
            or not np.isin(predictions, (0, 1)).all()
            or not np.isin(readings, (-1, 0, 1)).all()
        ):
            raise ValueError("invalid noiseless submission observation")
        n, m = predictions.shape
        table = Table(
            n, tuple(sum(int(x) << i for i, x in enumerate(col)) for col in predictions.T)
        )
        # Only the set of observed (test, bit) pairs matters to this actor.
        past = tuple((j, int(bit)) for j, bit in enumerate(readings) if bit != -1)
        move = self.actor(Observation(table, past, int(remaining[0])))
        result = np.zeros(n + 2, np.int64)
        result[-1] = m
        if type(move) is int:
            result[0] = move
        else:
            result[0] = m + ("identified", "ambiguous", "unresolved").index(move.verdict)
            result[1 + np.asarray(move.candidates, dtype=int)] = 1
            if move.separator is not None:
                result[-1] = move.separator
        return result

    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        if not deterministic:
            raise ValueError("this checkpoint adapter uses greedy inference")
        arrays = {key: np.asarray(value) for key, value in observation.items()}
        if arrays["predictions"].ndim == 2:
            return self.action(observation), state
        shape = arrays["predictions"].shape
        if (
            len(shape) != 3
            or not shape[0]
            or any(v.shape[:1] != shape[:1] for v in arrays.values())
        ):
            raise ValueError("inconsistent vectorized observation")
        return np.stack(
            [self.action({k: v[i] for k, v in arrays.items()}) for i in range(shape[0])]
        ), state


def environment(panel, budget):
    import gymnasium as gym

    import probefork.gym  # noqa: F401

    t = panel.compile()
    return gym.make(
        "ProbeFork-Submit-v0", pool=(panel,), n=t.n, m=t.m - 1, arm="left", budget=budget
    )


def rollout(policy, panel, budget, episodes=16):
    env = environment(panel, budget)
    result = Counter()
    try:
        for seed in range(episodes):
            observation, _ = env.reset(seed=seed)
            for step in range(budget + 1):
                move, _ = policy.predict(observation)
                if not env.action_space.contains(move):
                    raise RuntimeError("off-space action")
                observation, reward, done, truncated, info = env.step(move)
                if truncated or done != (step == budget):
                    raise RuntimeError("premature or absent terminal report")
                if done:
                    if info.get("spent") != budget or info["status"] == "illegal":
                        raise RuntimeError("bad report encoding")
                    verdict = info["status"] if info["valid"] else "invalid"
                    result[verdict] += 1
                    result["total_reward"] += int(reward)
    finally:
        env.close()
    return dict(result)


def sb3(policy):
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import DummyVecEnv

    pair = apparatus("optics", 0)
    env = DummyVecEnv([lambda: environment(pair.left, 3), lambda: environment(pair.right, 3)])
    env.seed(91)
    try:
        rewards, lengths = evaluate_policy(
            policy,
            env,
            n_eval_episodes=16,
            deterministic=True,
            return_episode_rewards=True,
            warn=False,
        )
    finally:
        env.close()
    if set(map(int, lengths)) != {4}:
        raise RuntimeError("expected three tests and one report")
    return dict(episodes=len(lengths), total_reward=float(sum(rewards)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=RELEASE)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--mode", choices=tuple(DEPLOYMENTS), default="basis")
    p.add_argument(
        "--sb3", action="store_true", help="also use the Stable-Baselines3 evaluation loop"
    )
    args = p.parse_args()
    actor = SubmitPolicy(JointPolicy.released(seed=args.seed, mode=args.mode, folder=args.folder))
    for name in ("circuit", "optics", "rewire", "wide"):
        panel = apparatus(name, 0).left
        for h in (3, 4):
            print(json.dumps(dict(cohort=name, budget=h, **rollout(actor, panel, h))), flush=True)
    if args.sb3:
        print(json.dumps(dict(sb3=sb3(actor))), flush=True)


if __name__ == "__main__":
    main()
