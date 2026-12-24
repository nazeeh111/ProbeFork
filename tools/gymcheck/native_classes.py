"""Replay a representative of every distinct public deployment trajectory in the registered Gym."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import probefork.gym  # noqa: F401 - register environments
from probefork.realize import construction, realize


def run(D: Path):
    base = Path("results/pooled-ppo")
    seeds = {}
    for seed in range(20000):
        rng = np.random.default_rng(seed)
        assert rng.integers(1) == 0
        i, j = rng.integers(24, size=2)
        seeds.setdefault(int(24 * i + j), seed)
        if len(seeds) == 576:
            break
    assert len(seeds) == 576
    pair = realize(construction("pooled"))
    stats = {}
    for serial in [True, False]:
        mode = "serial" if serial else "switching"
        for arm, panel in [("A", pair.left), ("B", pair.right)]:
            classes = {}
            grid = np.array(panel.compile().rows(), dtype=np.int8)
            for path in sorted(base.glob(f"{mode}-*/{arm}-*.npz")):
                with np.load(path, allow_pickle=False) as z:
                    for i, (acts, bits, grade, cost) in enumerate(
                        zip(z["actions"], z["readings"], z["success"], z["spent"], strict=True)
                    ):
                        key = acts.tobytes(), bits.tobytes(), int(grade), int(cost)
                        record = classes.setdefault(key, [i, acts.tolist(), bits, 0])
                        record[3] += 1
            env = gym.make("ProbeFork-Pooled-v0", pool=[panel], informative=True, serial=serial)
            rec = stats[f"{mode}/{arm}"] = dict(raw=0, classes=0, steps=0)
            for (_, _, reward, spent), (idx, ops, readings, multiplicity) in classes.items():
                obs, info = env.reset(seed=seeds[idx])
                assert not info and np.array_equal(obs["predictions"], grid)
                assert (obs["readings"] == -1).all() and obs["remaining"].item() == 9
                ended = False
                for op in ops:
                    if ended:
                        assert op == -1
                        continue
                    assert 0 <= op <= 12 and env.unwrapped.action_masks()[op]
                    obs, r, ended, trunc, info = env.step(op)
                    rec["steps"] += 1
                    assert not trunc
                    if not ended:
                        assert not info and not r
                assert ended and info["valid"] and info["spent"] == spent and r == reward
                assert np.array_equal(obs["readings"], readings)
                assert obs["remaining"].item() == 9 - spent
                rec["classes"] += 1
                rec["raw"] += multiplicity
            env.close()
            assert rec["raw"] == 5184
            print(mode, arm, rec, flush=True)
            (D / "native-classes.json").write_text(json.dumps(stats, indent=2) + "\n")
    totals = {k: sum(s[k] for s in stats.values()) for k in rec}
    assert totals["raw"] == 20736 and totals["classes"] == 8141
    print("totals", totals)


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
