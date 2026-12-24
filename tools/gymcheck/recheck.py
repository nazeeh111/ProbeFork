"""Regression controls for the counterexamples and unchanged saved policies."""

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from examples.pooled_ppo import exhaustive, run as evaluate
from probefork import Report, Table, prove_one, verify
from probefork.realize import construction, realize
from probefork.robust import ErrorOracle, check_collision, collision, support


def run(D: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    versions = {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in ["probefork/core.py", "probefork/robust.py", "examples/pooled_ppo.py"]
    }
    print("versions", versions)
    t = Table(2, (1, 1, 1))
    assert ErrorOracle(t).probability(0, iter(((0, 1), (1, 1)))) == 1
    for row in [{0: 42, 1: 999}, {0, 1}, bytes((0, 1)), (0, True), (0, 1.0), (0,), [0, 1, 2]]:
        assert not verify(t, (row,), Report("identified", (0,)), budget=1)
        for helper in (support, prove_one):
            try:
                helper(t, (row,))
            except ValueError:
                pass
            else:
                raise AssertionError("malformed row")
    assert verify(t, ((0, 1),), Report("identified", (0,)), budget=1)
    print("Rejected 7 malformed rows on both readers and accepted canonical control")
    nprob = ncoll = 0
    for cols in [(1, 1, 1), (1, 1, 2), (0, 1, 1), (1, 2, 4), (5, 3, 2)]:
        t = Table(3, cols)
        oracle = ErrorOracle(t)
        for part in product((-1, 0, 1), repeat=3):
            h = tuple((j, b) for j, b in enumerate(part) if b >= 0)
            try:
                support(t, h)
            except ValueError:
                continue
            for k in range(4 - len(h)):
                assert (
                    oracle.probability(k, h)
                    == oracle.probability(k, iter(h))
                    == oracle.probability(k, list(h))
                )
                nprob += 1
            c = collision(t, h)
            assert c == collision(t, iter(h))
            if c is not None:
                assert check_collision(t, iter(h), c)
                ncoll += 1
    print("Equivalent tuple/iterator conditional probabilities", nprob, "collision proofs", ncoll)
    f = realize(construction("pooled"))

    class BadActor:
        def __init__(self, mode):
            self.mode = mode

        def predict(self, obs, deterministic, action_masks):
            n = len(action_masks)
            mode = self.mode
            if mode == "mask_write":
                action_masks[:] = True
                obs["readings"][:] = 1
                return np.full(n, 6), None
            if mode == "batch_leak":
                return np.arange(n) % 6, None
            if mode == "scalar":
                return np.array(1), None
            if mode == "column":
                return np.ones((n, 1), dtype=int), None
            if mode == "float":
                return np.ones(n, dtype=float), None
            if mode == "bool":
                return np.ones(n, dtype=bool), None
            if mode == "overflow":
                return np.full(n, 2**64 - 1, dtype=np.uint64), None
            return np.full(n, int(mode), dtype=np.int64), None

    modes = [
        "mask_write",
        "batch_leak",
        "scalar",
        "column",
        "float",
        "bool",
        "overflow",
        "-1",
        "-2",
        "13",
    ]
    for serial, panel in product([True, False], [f.left, f.right]):
        t = panel.compile()
        checks = 0
        for mode in modes:
            if not serial and mode == "mask_write":
                continue
            try:
                exhaustive(t, serial, BadActor(mode))
            except ValueError as e:
                assert (
                    "different actions" in str(e)
                    if mode == "batch_leak"
                    else "invalid reading" in str(e)
                )
                checks += 1
            else:
                raise AssertionError(mode)
        print(
            "serial",
            serial,
            "arm",
            "A" if panel == f.left else "B",
            "illegal batch actions rejected",
            checks,
        )
    for path in sorted(Path("results/pooled-ppo").glob("*-*")):
        c = json.loads((path / "summary.json").read_text())
        assert evaluate(path, c["serial"], c["seed"], c["steps"], check=True) == c
        print("saved policy replay passed", path)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in versions.items())
    print("Passed, all three input hashes stable")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
