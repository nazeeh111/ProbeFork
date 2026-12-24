"""Reach every hidden row/flip combination by normal reset seeds, avoiding private state."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import probefork.gym  # noqa: F401 - register environments
from probefork.realize import construction, realize


def run(D: Path):
    panel = realize(construction("information"), "aperture").left
    t = panel.compile()
    m, n = t.m, t.n
    assert (m, n) == (5, 16)
    seeds = {}
    for seed in range(100000):
        rng = np.random.default_rng(seed)
        rng.integers(1)
        row = int(rng.integers(n))
        flip = int(rng.integers(m * 10))
        if flip >= m:
            flip = None
        seeds.setdefault((row, flip), seed)
        if len(seeds) == (m + 1) * n:
            break
    assert len(seeds) == 96
    env = gym.make("ProbeFork-OneError-v0", track="submit", pool=[panel], n=n, m=m - 1, budget=m)
    stats = dict(
        total=0,
        certified=0,
        unresolved=0,
        rejected_lucky_at_reset=0,
        rejected_incomplete_at_full_budget=0,
        public_mask_checks=0,
    )
    for (row, flip), seed in seeds.items():
        # Verify a lucky positive guess cannot exploit the reset seed.
        obs, info = env.reset(seed=seed)
        _, r, ended, truncated, grade = env.step(
            np.array([m, *[int(i == row) for i in range(n)], m])
        )
        assert r == -1 and ended and not truncated and grade["unjustified"]
        stats["rejected_lucky_at_reset"] += 1
        for forged in [False, True]:
            obs, info = env.reset(seed=seed)
            assert not info and obs["predictions"].tolist() == list(map(list, t.rows()))
            for k in range(m):
                expected = [j >= k for j in range(m)] + [True] * (3 + 2 * n + m + 1)
                assert env.unwrapped.action_masks().tolist() == expected
                stats["public_mask_checks"] += 1
                obs, r, ended, truncated, info = env.step(np.array([k, *([0] * n), m]))
                assert not r and not ended and not truncated and not info
                assert obs["readings"][k] == (t.rows()[row][k] ^ (k == flip))
            assert env.unwrapped.action_masks().tolist() == [False] * m + [True] * (
                3 + 2 * n + m + 1
            )
            readings = obs["readings"].tolist()
            feasible = [
                i for i, w in enumerate(t.rows()) if sum(a != b for a, b in zip(w, readings)) <= 1
            ]
            assert row in feasible
            sep = next((j for j in range(m) if len({t.rows()[i][j] for i in feasible}) > 1), m)
            if forged:
                if len(feasible) == 1:
                    break
                op = m
                bits = [int(i == row) for i in range(n)]
                sep = m
            else:
                op = m if len(feasible) == 1 else (m + 1 if sep == m else m + 2)
                bits = [int(i in feasible) for i in range(n)]
            obs, r, ended, truncated, info = env.step(np.array([op, *bits, sep]))
            assert ended and not truncated and info["spent"] == m
            if forged:
                assert r == -1 and info["unjustified"] and not info["valid"]
                stats["rejected_incomplete_at_full_budget"] += 1
            else:
                assert r == float(op != m + 2) and info["valid"]
                stats["total"] += 1
                stats["certified" if r == 1 else "unresolved"] += 1
    env.close()
    print(stats)
    (D / "one-error-gym.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
