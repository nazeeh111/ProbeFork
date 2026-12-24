"""Independently reproduce training in the four partner assignments.

This uses the earlier Python context audit's public features, scalar network
and weight reader. No experiment code, native kernels or production optimizer
loop are imported. The output cache is for resuming trusted local work.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch

from tools import check_contexts as ref

from .exact import check

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results"
LEDGER = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"
RULES = ("conventional", "reciprocal", "cycle", "average")
STEPS = 384
REPORTS = [1, *range(32, STEPS + 1, 32)]


def inputs():
    ledger = STUDY / "audit/provenance/ledger.json"
    check(ref.checksum(ledger) == LEDGER, "unexpected ledger")
    inventory = ref.decode(ledger.read_bytes())
    path = "datasets/matched.jsonl.gz"
    check(ref.checksum(STUDY / path) == inventory["inputs"][path], "training library")
    data = list(ref.records(STUDY / path))
    check(
        all(r["id"] == f"matched-{i:05d}" and r["n"] == 16 for i, r in enumerate(data)),
        "source systems",
    )
    pairs = np.stack([ref.columns(data, None, side) for side in ("left", "right")], axis=1)
    check(pairs.shape == (1536, 2, 7), "pair geometry")
    bankpath = STUDY / "models/smol-bank.npz"
    check(ref.checksum(bankpath) == ref.BANK_HASH, "wrong pretrained bank")
    bank = ref.archive(bankpath)
    return pairs, {k: bank[k] for k in ("gate", "base", "norm")}, inventory


def feature_lookup(pairs):
    """Compute each public input on demand, keyed only by public information."""
    menus = [tuple(map(int, c)) for c in pairs.reshape(-1, 7)]

    @lru_cache(maxsize=262144)
    def get(menu, survivors, horizon):
        return ref.features(menus[menu], survivors, horizon)

    return get


def records(folder, seed, rule, pairs, bank):
    key = f"{rule}-{seed}"
    prefix = folder / "weights" / key
    paths = [prefix.with_suffix(ext) for ext in (".jsonl", ".npz", ".safetensors")]
    pin = {p.name: ref.checksum(p) for p in paths}
    log = [ref.decode(line) for line in paths[0].read_bytes().splitlines()]
    cfg, state = ref.load_weights(paths[2], bank)
    target = {
        "method": rule,
        "seed": seed,
        "block": 4,
        "optimizer": "Adam",
        "bank": ref.BANK_HASH,
        "steps": STEPS,
        "seed_offset": 68000000,
        "horizons": [3, 4],
        "alpha": 0.5,
        "entropy": 0.005,
        "lr": 0.005,
        "clip": 1.0,
        "systems": 24,
        "pairs": sha256(pairs.tobytes()).hexdigest(),
    }
    check(log[0] == {"config": target} and cfg == target, f"wrong run {key}")
    check([r["step"] for r in log[1:]] == REPORTS, "missing training log")
    check(
        log[-1]["archive"] == pin[paths[1].name] and log[-1]["weights"] == pin[paths[2].name],
        "stale training evidence",
    )
    raw = ref.archive(paths[1])
    fields = {
        "indices": ((STEPS, 24), np.uint16),
        "truth": ((STEPS, 24), np.uint8),
        "tests": ((STEPS, 96, 4), np.int8),
        "reward": ((STEPS, 96), np.uint8),
        "gradient": ((28033,), np.float32),
    }
    check(raw.keys() == fields.keys(), "training archive fields")
    for name, (shape, kind) in fields.items():
        check(raw[name].shape == shape and raw[name].dtype == kind, "invalid " + name)
    check(np.all(raw["tests"][::2, :, 3] == -2), "misplaced horizon padding")
    return pin, log[1:], raw, state


def draws(seed, pairs):
    rng = np.random.Generator(np.random.PCG64(68000000 + seed))
    exposure = sha256()
    for step in range(STEPS):
        horizon = 3 + step % 2
        idx = rng.choice(1536, size=24)
        row = np.repeat(rng.integers(16, size=24, dtype=np.uint32), 4)
        ids = np.repeat(2 * idx, 4) + np.arange(96) % 2
        columns = pairs.reshape(-1, 7)[ids]
        eps = rng.gumbel(size=(horizon, 96, 7)).astype(np.float32)
        exposure.update(bytes([horizon]))
        for array in (idx, columns, row, eps):
            exposure.update(array.tobytes())
        yield idx, ids, columns, row, eps, exposure.hexdigest()


def episodes(actor, features, ids, columns, row, eps):
    """Each episode has its own categorical draw, even at a repeated setting."""
    agree = np.where((columns >> row[:, None]) & 1, columns, columns ^ 65535)
    complete = np.bitwise_and.reduce(agree, axis=1)
    current = np.full(96, 65535, np.uint32)
    moves = np.full((96, len(eps)), -1, np.int16)
    logs = entropy = 0.0
    for t, draw in enumerate(eps):
        valid = (agree & current[:, None]) != current[:, None]
        active = current != complete
        check(np.array_equal(active, valid.any(axis=1)), "bad termination test")
        valid[~active, 0] = True
        x = np.stack(
            [features(int(i), int(s), len(eps) - t) for i, s in zip(ids, current, strict=True)]
        )
        z = ref.logits(actor, torch.from_numpy(x), valid)
        action = np.argmax(z.detach().numpy() + draw, axis=1)
        check(valid[np.arange(96), action].all(), "invalid decision")
        lp = z.log_softmax(1)
        # Match the training graph's order. Reversing these independent
        # operations changes float32 gradient accumulation in backward().
        entropy = entropy - (lp.exp() * lp).sum(1)
        logs = logs + lp.gather(1, torch.from_numpy(action[:, None])).squeeze(1)
        moves[active, t] = action[active]
        current &= agree[np.arange(96), action]
    return moves, torch.from_numpy((current == complete).astype(np.float32)), logs, entropy


def adjusted(centered, method):
    values = centered.reshape(-1, 2, 2)
    if method == "conventional":
        return centered
    if method == "reciprocal":
        opposite = values.flip(2)
    elif method == "cycle":
        opposite = values.flatten(1).roll(-1, dims=1)
    elif method == "average":
        opposite = values.mean(1, keepdim=True).flip(2).expand_as(values)
    else:
        raise ValueError("unknown intervention")
    return centered - 0.5 * opposite.flatten()


def orbit(actor, logs, entropy, centered):
    """Test all four exchanges in the group on the first full minibatch."""

    def gradient(order, rule):
        idx = torch.arange(96).reshape(-1, 4)[:, order].flatten()
        y = adjusted(centered[idx], rule)
        obj = -(y * logs[idx] + 0.005 * entropy[idx]).mean()
        parts = torch.autograd.grad(obj, tuple(actor.parameters()), retain_graph=True)
        return torch.nn.utils.parameters_to_vector(parts).double()

    exchanges = ([0, 1, 2, 3], [2, 1, 0, 3], [0, 3, 2, 1], [2, 3, 0, 1])
    target = gradient(exchanges[0], "average")
    errors = {}
    for name in ("reciprocal", "cycle"):
        vectors = torch.stack([gradient(order, name) for order in exchanges])
        residual = (vectors.mean(0) - target).norm().item()
        gap = residual / max(1.0, target.norm().item())
        check(gap < 1e-5, "invalid averaged gradient")
        errors[name] = gap
    return errors


def refit(pairs, bank, features, seed, rule, logs, raw, state):
    actor = ref.actor(seed, bank)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.005)
    baseline = [0.5, 0.5]
    trace = sha256()
    window = []
    report = {r["step"]: r for r in logs}
    measures = ("reward", "tests", "entropy", "adv_ms", "loss", "norm", "clipped")
    check(sum(p.numel() for p in actor.parameters() if p.requires_grad) == 28033, "parameters")
    for i, (ix, ids, cols, rows, eps, digest) in enumerate(draws(seed, pairs)):
        check(np.array_equal(raw["indices"][i], ix), "training sample mismatch")
        check(np.array_equal(raw["truth"][i], rows[::4]), "training truth mismatch")
        moves, reward, logs, entropy = episodes(actor, features, ids, cols, rows, eps)
        check(
            np.array_equal(raw["tests"][i, :, : len(eps)], moves)
            and np.array_equal(raw["reward"][i], reward.numpy()),
            f"trajectory mismatch at {rule}-{seed} step {i + 1}",
        )
        trace.update(moves.tobytes())
        trace.update(reward.numpy().tobytes())
        y = reward - baseline[i % 2]
        if i == 0 and rule == "average":
            residual = orbit(actor, logs, entropy, y)
        values = adjusted(y, rule)
        objective = -(values * logs + 0.005 * entropy).mean()
        actor.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        if i == 0:
            gradient = torch.nn.utils.parameters_to_vector([p.grad for p in actor.parameters()])
            check(np.array_equal(gradient.numpy(), raw["gradient"]), "first clipped gradient")
        optimizer.step()
        score = reward.mean().item()
        baseline[i % 2] = 0.95 * baseline[i % 2] + 0.05 * score
        window.append(
            [
                score,
                np.count_nonzero(moves != -1) / 96,
                entropy.mean().item(),
                values.square().mean().item(),
                objective.item(),
                norm.item(),
                float(norm > 1),
            ]
        )
        if i + 1 in report:
            record = report[i + 1]
            check(
                record["exposure"] == digest
                and record["trace"] == trace.hexdigest()
                and record["episodes"] == 96 * (i + 1)
                and record["window"] == len(window),
                "training window mismatch",
            )
            check(
                np.array_equal(np.mean(window, axis=0), [record[k] for k in measures]),
                f"learning curve mismatch at {rule}-{seed} step {i + 1}",
            )
            window.clear()
    check(
        all(np.array_equal(t.numpy(), state[k]) for k, t in actor.state_dict().items()),
        "final optimizer weights differ",
    )
    return {
        "steps": STEPS,
        "tests": int(np.count_nonzero(raw["tests"] >= 0)),
        "certified": int(raw["reward"].sum()),
        "first_norm": report[1]["norm"],
        "exposure": report[STEPS]["exposure"],
        "trace": report[STEPS]["trace"],
        "orbit": residual if rule == "average" else {},
    }


def cache_key(pin):
    return {
        "program": ref.checksum(Path(__file__)),
        "reference": ref.checksum(Path(ref.__file__)),
        "ledger": LEDGER,
        "files": pin,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="new or trusted local replay directory")
    p.add_argument("--folder", type=Path, default=STUDY / "partners")
    p.add_argument("--seeds", type=int, nargs="+", choices=ref.SEEDS, default=ref.SEEDS)
    a = p.parse_args()
    ref.load_numeric(strict=True)
    pairs, bank, _ = inputs()
    lookup = feature_lookup(pairs)
    a.cache.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for rule in RULES:
            key = f"{rule}-{seed}"
            pin, log, raw, state = records(a.folder, seed, rule, pairs, bank)
            path = a.cache / (key + ".json")
            identity = cache_key(pin)
            if path.exists():
                check(ref.decode(path.read_bytes())["identity"] == identity, "stale local cache")
                print(f"Reusing {key}", file=sys.stderr)
                continue
            started, cpu = monotonic(), process_time()
            result = refit(pairs, bank, lookup, seed, rule, log, raw, state)
            with path.open("x") as f:
                json.dump({"identity": identity, "result": result}, f, indent=2, allow_nan=False)
                print(file=f)
            print(
                f"Verified {key} in {monotonic() - started:.1f}s "
                f"({process_time() - cpu:.2f}s CPU), {lookup.cache_info()}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
