"""Independent full optimizer replay for the correspondence experiment.

Reuses the Python actor, sensor features and action sampler from the earlier
audits. No production experiment, model or native kernel is imported.
Pass a new directory for verification from scratch. Reusing a directory
requires trusting its locally produced receipts.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch

from tools import check_contexts as ref
from tools.gradcheck import partner_fit as shared

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "results/correspondence"
MODES = ("own", "aligned", "shuffled", "averaged")
STEPS = 384
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
PROTOCOL = "512c4521e805fdc0d73e8c1f7894b3de3adbf5ac23625e8423d5c35167803a50"
PANELS = "6d82d6aeab62ca3941294e4d0ab90f6e11d9e7694e6cc71ae1abd6020c013125"
SOURCES = {
    "correspondence/train.py": "67897cb2d0fd1bd64d1c43dcbd7669b2f6d05465c730e5103b3ae5470f031e89",
    "kernels.cpp": "27c8772e58947fbca1cfee57f9bcd076c9b138d73e429662e50e3f79bea7f455",
    "smol.py": "d89f6fcea76a32529a148b804874a3d7d9597f25c6406e132098bbe310ce90e0",
    "train.py": "30b1ccf616f66e61f95e724bff1bde312b6db59156048628f3dc6dc0efefc784",
}
REPORTS = (1, *range(32, STEPS + 1, 32))
METRICS = ("marginal", "joint", "credit", "entropy", "loss", "norm", "clipped")
require = ref.require


def version():
    return {
        "programs": {
            p.name: ref.checksum(p) for p in map(Path, (__file__, ref.__file__, shared.__file__))
        },
        "protocol": PROTOCOL,
        "source_ledger": shared.LEDGER,
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
    }


def load_inputs():
    ref.load_numeric(strict=True)
    spec = {
        **SOURCES,
        "correspondence/PROTOCOL.md": PROTOCOL,
        "correspondence/panels.json": PANELS,
        "run.json": "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99",
    }
    for name, pin in spec.items():
        require(ref.checksum(ROOT / "experiments" / name) == pin, "source drift in " + name)
    pairs, bank, _ = shared.inputs()
    return pairs, bank


def read_run(folder, mode, seed, pairs, bank):
    key = f"{mode}-{seed}"
    prefix = folder / "weights" / key
    log, archive, weights = [prefix.with_suffix(ext) for ext in (".jsonl", ".npz", ".safetensors")]
    pins = {p.name: ref.checksum(p) for p in (log, archive, weights)}
    lines = [ref.decode(line) for line in log.read_bytes().splitlines()]
    target = {
        "study": "correspondence",
        "bank": ref.BANK_HASH,
        "population": sha256(pairs.tobytes()).hexdigest(),
        "sources": SOURCES,
        "protocol": PROTOCOL,
        "seed": seed,
        "mode": mode,
        "steps": STEPS,
        "stream": 74000000,
        "horizons": [3, 4],
        "systems": 3,
        "batch": 96,
        "lr": 0.005,
        "entropy": 0.005,
        "baseline": 0.5,
        "cap": 1.0,
    }
    config, state = ref.load_weights(weights, bank)
    require(lines[0] == {"config": target} and config == target, f"wrong run {key}")
    require(tuple(line["step"] for line in lines[1:]) == REPORTS, f"incomplete log {key}")
    require(
        lines[-1]["weights"] == pins[weights.name] and lines[-1]["archive"] == pins[archive.name],
        "run checksum",
    )
    schema = {
        "indices": ((STEPS, 3), np.uint16),
        "permutation": ((STEPS, 3, 16), np.uint8),
        "reward": ((STEPS, 96), np.uint8),
        "multiplier": ((STEPS, 96), np.float32),
        "tests": ((STEPS, 96, 4), np.int8),
        "gradient": ((28033,), np.float32),
    }
    data = ref.archive(archive)
    require(data.keys() == schema.keys(), "run fields")
    for name, (shape, dtype) in schema.items():
        require(data[name].shape == shape and data[name].dtype == dtype, f"invalid {key} {name}")
    require(np.all(data["tests"][::2, :, 3] == -2), "wrong horizon padding")
    require(
        np.isfinite(data["multiplier"]).all() and np.isfinite(data["gradient"]).all(),
        "invalid floats",
    )
    return pins, {r["step"]: r for r in lines[1:]}, data, state


def draws(pairs, seed):
    """Rebuild the common 96-episode exposure in system, row, arm order."""
    rng = np.random.Generator(np.random.PCG64(74000000 + seed))
    j = np.arange(96)
    rows = ((j // 2) % 16).astype(np.uint32)
    cumulative = sha256()
    for step in range(STEPS):
        horizon = 3 + step % 2
        indices = rng.choice(1536, size=3)
        menu_ids = 2 * indices[j // 32] + (j % 2)
        columns = pairs.reshape(-1, 7)[menu_ids]
        noise = rng.gumbel(size=(horizon, 96, 7)).astype(np.float32)
        permutations = np.tile(np.arange(16), (3, 1))
        for row in permutations:
            rng.shuffle(row)
        cumulative.update(bytes([horizon]))
        for x in (indices, columns, rows, noise, permutations):
            cumulative.update(x.tobytes())
        yield indices, menu_ids, columns, rows, noise, permutations, cumulative.hexdigest()


def credit(rewards, permutations):
    """Use one perfect matching per system and sum over all opposite partners."""
    samples = rewards.numpy().reshape(3, 16, 2)
    # Matrix [s,i,j] contains the product for left i and right j.
    cross = samples[:, :, 0, None] * samples[:, None, :, 1]
    identity = np.diagonal(cross, axis1=1, axis2=2)
    average = np.stack((cross.mean(-1), cross.mean(-2)), axis=-1)
    assignment = np.eye(16, dtype=np.float32)[permutations]
    matched = cross * assignment
    shuffled = np.stack((matched.sum(-1), matched.sum(-2)), axis=-1)
    require(np.all(assignment.sum(1) == 1), "invalid bijection")
    require(
        np.array_equal(
            shuffled[:, :, 0], np.take_along_axis(shuffled[:, :, 1], permutations, axis=1)
        ),
        "asymmetric shuffled credit",
    )
    return {
        "own": rewards,
        "aligned": torch.from_numpy(identity.repeat(2, axis=-1).reshape(-1)),
        "shuffled": torch.from_numpy(shuffled.reshape(-1)),
        "averaged": torch.from_numpy(average.reshape(-1)),
    }


def replay(mode, seed, pairs, bank, lookup, reports, data, state):
    network = ref.actor(seed, bank)
    weights = tuple(network.parameters())
    require(sum(p.numel() for p in weights if p.requires_grad) == 28033, "trainable width")
    solver = torch.optim.Adam(weights, lr=0.005)
    trace = sha256()
    baseline = [0.5, 0.5]
    window = []
    shots = 0
    for i, (ix, ids, cols, rows, noise, order, digest) in enumerate(draws(pairs, seed)):
        step = i + 1
        prefix = f"{mode}-{seed} step {step}"
        require(np.array_equal(ix, data["indices"][i]), f"{prefix} systems")
        require(np.array_equal(order, data["permutation"][i]), f"{prefix} permutations")
        actions, reward, lp, entropy = shared.episodes(network, lookup, ids, cols, rows, noise)
        require(np.array_equal(actions, data["tests"][i, :, : len(noise)]), f"{prefix} action path")
        require(np.array_equal(reward.numpy(), data["reward"][i]), f"{prefix} reward")
        all_credit = credit(reward, order)
        chosen = all_credit[mode]
        advantage = chosen - baseline[i % 2]
        require(np.array_equal(advantage.numpy(), data["multiplier"][i]), f"{prefix} credit")
        objective = -(advantage * lp + 0.005 * entropy).mean()
        network.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
        if not i:
            direct = torch.nn.utils.parameters_to_vector([p.grad for p in weights]).numpy()
            require(np.array_equal(direct, data["gradient"]), f"{prefix} first gradient")
        solver.step()
        score = chosen.mean().item()
        baseline[i % 2] = 0.95 * baseline[i % 2] + 0.05 * score
        for v in (actions, reward.numpy(), advantage.numpy()):
            trace.update(v.tobytes())
        shots += int(np.count_nonzero(actions >= 0))
        window.append(
            [
                reward.mean().item(),
                all_credit["aligned"].mean().item(),
                score,
                entropy.mean().item(),
                objective.item(),
                norm.item(),
                float(norm > 1),
            ]
        )
        if step in reports:
            logged = reports[step]
            require(
                logged["exposure"] == digest
                and logged["trace"] == trace.hexdigest()
                and logged["measurements"] == shots
                and logged["window"] == len(window)
                and logged["episodes"] == step * 96,
                f"{prefix} schedule, trace or counts",
            )
            require(
                np.array_equal(np.mean(window, 0), [logged[k] for k in METRICS]),
                f"{prefix} learning curve",
            )
            window.clear()
    require(
        all(np.array_equal(t.numpy(), state[name]) for name, t in network.state_dict().items()),
        f"{mode}-{seed} final weights",
    )
    return summary(mode, seed, reports, data)


def summary(mode, seed, reports, data):
    return {
        "steps": STEPS,
        "episodes": 96 * STEPS,
        "padded": 96 * (STEPS // 2) * 7,
        "purchases": int(np.count_nonzero(data["tests"] >= 0)),
        "verified": int(data["reward"].sum()),
        "joint": int(np.all(data["reward"].reshape(-1, 2) == 1, axis=1).sum()),
        "gradient": sha256(data["gradient"].tobytes()).hexdigest(),
        "exposure": reports[STEPS]["exposure"],
        "history": reports[STEPS]["trace"],
        "weights": reports[STEPS]["weights"],
        "cpu": reports[STEPS]["cpu"],
        "wall": reports[STEPS]["wall"],
    }


def audits(folder, cache, available):
    pairs, bank = load_inputs()
    lookup = shared.feature_lookup(pairs)
    cache.mkdir(exist_ok=True, parents=True)
    build = version()
    for seed in SEEDS:
        for mode in MODES:
            key = f"{mode}-{seed}"
            receipt = cache / (key + ".json")
            if available and not (folder / "weights" / f"{key}.jsonl").exists():
                print(f"Partial audit. No completed training log for {key}", flush=True)
                return
            pins, reports, data, state = read_run(folder, mode, seed, pairs, bank)
            identity = {"name": key, **build, "inputs": pins}
            if receipt.exists():
                result = ref.decode(receipt.read_bytes())
                require(
                    result["identity"] == identity
                    and result["result"] == summary(mode, seed, reports, data),
                    f"stale replay {key}",
                )
                print(f"Verified cached fit {key}", flush=True)
                continue
            started, cpu = monotonic(), process_time()
            result = replay(mode, seed, pairs, bank, lookup, reports, data, state)
            with receipt.open("x") as f:
                json.dump({"identity": identity, "result": result}, f, indent=2, allow_nan=False)
                print(file=f)
            print(
                f"Reproduced {key} in {monotonic() - started:.1f}s ({process_time() - cpu:.2f}s CPU)",
                flush=True,
            )
    print("All 48 fits checked", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--available", action="store_true", help="stop at the first unrecorded run")
    a = p.parse_args()
    audits(a.folder, a.cache, a.available)


if __name__ == "__main__":
    main()
