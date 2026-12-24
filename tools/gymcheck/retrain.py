"""Read baseline checkpoints as numerical files only. Refit in isolated fresh directories."""

import json
import sys
from pathlib import Path

import gymnasium
import numpy as np
import sb3_contrib
import stable_baselines3
import torch

from examples import maskable_ppo, pooled_ppo
from tools.check_pooled_ppo import audit


def run(D: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        {m.__name__: m.__version__ for m in (np, gymnasium, sb3_contrib, torch, stable_baselines3)}
    )
    base = Path("results/pooled-ppo")
    reports = []
    for folder in sorted(base.glob("*-*")):
        config = json.loads((folder / "summary.json").read_text())
        seed = config["seed"]
        steps = config["steps"]
        serial = config["serial"]
        r = pooled_ppo.run(folder, serial, seed, steps, check=True)
        assert r == config
        n = audit(folder)
        reports.append(n)
        print(folder, "replay", n["training"])
    actual = sorted(
        json.loads((base / "evidence.json").read_text()), key=lambda r: (r["seed"], r["serial"])
    )
    assert sorted(reports, key=lambda r: (r["seed"], r["serial"])) == actual
    print("evidence record matched")
    test = D / "reruns"
    test.mkdir(exist_ok=True)
    if not (test / "single/rollouts.json").exists():
        sys.argv = ["examples.maskable_ppo", "--output", str(test / "single")]
        maskable_ppo.main()
    a, b = [
        json.loads(p.read_bytes())
        for p in [test / "single/rollouts.json", Path("results/sb3/rollouts.json")]
    ]
    print(
        "single: whole file match",
        a == b,
        "before same",
        sum(x == y for x, y in zip(a["before"], b["before"], strict=True)),
        "after same",
        sum(x == y for x, y in zip(a["after"], b["after"], strict=True)),
    )
    for folder in sorted(base.glob("*-*")):
        config = json.loads((folder / "summary.json").read_text())
        seed = config["seed"]
        steps = config["steps"]
        serial = config["serial"]
        out = test / folder.name
        if not out.exists():
            out.mkdir()
            pooled_ppo.run(out, serial, seed, steps, check=False)
        assert (out / "summary.json").exists()
        print(folder, "summary match", json.loads((out / "summary.json").read_text()) == config)
        mismatched = {}
        for f in sorted(folder.glob("*.npz")):
            with (
                np.load(f, allow_pickle=False) as x,
                np.load(out / f.name, allow_pickle=False) as y,
            ):
                assert set(x) == set(y)
                diffkeys = [
                    k for k in x if x[k].dtype != y[k].dtype or not np.array_equal(x[k], y[k])
                ]
                if diffkeys:
                    mismatched[f.name] = diffkeys
        print(folder, "array mismatches", mismatched)
    print("Finished")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
