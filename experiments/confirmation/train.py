"""Fresh-seed replication using the frozen size-transfer schedule."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from experiments.catalog import canonical
from experiments.curriculum import load_bank
from experiments.merge import write_npz
from experiments.partners import checked_run, parameters
from experiments.strict.data import (
    BANK,
    HOME,
    arrange,
    digest,
    population,
    require,
    schedule,
)
from experiments.strict.train import configuration as original_configuration
from experiments.train import journey, restore, scoring

HERE = Path(__file__).resolve().parent
PROTOCOL = "498d68f12d73dd2755ab3c3e25791a142f78df89aab5be53dd3fe0375103e91e"
MODES = ("together", "paired", "rotated")
SEEDS = tuple(range(17001, 17065))
SMOKE = (907,)
STREAM = 91_000_000


def configuration(seed, mode, steps, data):
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed confirmation protocol")
    require(mode in MODES, "unknown condition")
    original = "together" if mode == "together" else "paired"
    cfg = original_configuration(seed, original, steps, data)
    cfg.update(
        study="confirmation",
        mode=mode,
        parent=cfg["protocol"],
        protocol=PROTOCOL,
        offset_stream=STREAM,
    )
    cfg["sources"]["confirmation/train.py"] = digest(Path(__file__))
    return cfg


def offsets(seed, steps):
    return np.random.default_rng(STREAM + seed).integers(1, 48, size=steps, dtype=np.int64)


def matching(separation):
    """Reciprocal matching of the two slots. Zero gives the true partner."""
    require(separation.ndim == 1 and separation.dtype == np.int64, "invalid offsets")
    require(np.all((0 <= separation) & (separation < 48)), "offset out of range")
    index = np.arange(96)
    sign = 1 - 2 * (index % 2)
    out = (index + sign + 2 * sign * separation[:, None]) % 96
    require(np.all(np.take_along_axis(out, out, axis=1) == index), "nonreciprocal")
    require(np.all((out // 2 == index // 2) == (separation[:, None] == 0)), "incorrect pairing")
    return out


def archive(draw, seed):
    """Store every draw except regenerated action noise. Pin its exact values."""
    keep = {k: v for k, v in draw.items() if k != "noise"}
    return dict(
        **keep,
        offsets=offsets(seed, len(draw["index"])),
        noise_sha256=np.asarray(sha256(draw["noise"].tobytes()).hexdigest()),
    )


def run_one(folder, seed, mode, bank, data, draw, refit):
    # The learning loop mirrors strict.train.run_one. All three schedules
    # are identical. Only the coefficient and credit recipient vary.
    ids, cols, rows, noise = arrange(data, draw, "together")
    steps = len(ids)
    spec = configuration(seed, mode, steps, data)
    prefix = folder / "weights" / f"{mode}-{seed}"
    log = prefix.with_suffix(".jsonl")
    file = prefix.with_suffix(".npz")
    weights = prefix.with_suffix(".safetensors")
    logged = log.exists()
    if logged:
        expected, history, arrays = checked_run(prefix, spec)
        if not refit:
            print(prefix.name, "checked existing run", flush=True)
            return
    elif refit:
        raise FileNotFoundError(log)
    policy = scoring("smol", seed, bank)
    opt = torch.optim.Adam(policy.parameters(), lr=spec["lr"])
    shifts = offsets(seed, steps) if mode == "rotated" else np.zeros(steps, dtype=np.int64)
    partners = torch.from_numpy(matching(shifts))
    baseline = 0.5
    rec = dict(
        ids=ids,
        tests=np.empty((steps, 96, 3), np.int8),
        reward=np.empty((steps, 96), np.uint8),
        multiplier=np.empty((steps, 96), np.float32),
    )
    snapshots = [{"config": spec}]
    start, clock = time.process_time(), time.perf_counter()
    exposure, trace = sha256(), sha256()
    accum = np.zeros(7)
    measurements = count = 0
    for i in range(steps):
        for a in (ids, cols, rows, noise):
            exposure.update(a[i].tobytes())
        r, lp, ent, tests, _ = journey(
            policy, "smol", 16, cols[i], rows[i], 3, torch.from_numpy(noise[i])
        )
        centered = r - baseline
        partner = centered[partners[i]]
        scale = centered - spec["alpha"] * partner
        loss = -(lp * scale + spec["entropy"] * ent).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), spec["cap"], error_if_nonfinite=True
        )
        if not i:
            rec["gradient"] = parameters(policy).numpy().copy()
        opt.step()
        baseline = 0.95 * baseline + 0.05 * r.mean().item()
        rec["tests"][i] = tests
        rec["reward"][i] = r.numpy()
        rec["multiplier"][i] = scale.numpy()
        for field in ("tests", "reward", "multiplier"):
            trace.update(rec[field][i].tobytes())
        measurements += int((tests >= 0).sum())
        accum += [
            r.mean().item(),
            scale.square().mean().item(),
            (centered * partner).mean().item(),
            ent.mean().item(),
            loss.item(),
            gn.item(),
            float(gn > spec["cap"]),
        ]
        count += 1
        step = i + 1
        if step == 1 or step % 32 == 0 or step == steps:
            stats = dict(
                zip(
                    (
                        "reward",
                        "multiplier_ms",
                        "adjacent_product",
                        "entropy",
                        "loss",
                        "norm",
                        "clipped",
                    ),
                    (accum / count).tolist(),
                    strict=True,
                )
            )
            stats.update(
                step=step,
                episodes=96 * step,
                measurements=measurements,
                window=count,
                exposure=exposure.hexdigest(),
                trace=trace.hexdigest(),
            )
            if logged:
                require(
                    all(history[len(snapshots)][k] == v for k, v in stats.items()), "refit diverged"
                )
            stats.update(cpu=time.process_time() - start, wall=time.perf_counter() - clock)
            snapshots.append(stats)
            accum.fill(0)
            count = 0
    if logged:
        require(
            set(arrays) == set(rec) and all(np.array_equal(v, arrays[k]) for k, v in rec.items()),
            "recorded training differs",
        )
        saved = expected
    else:
        write_npz(file, **rec)
        if not weights.exists():
            save_file(policy.state_dict(), str(weights), metadata={"config": canonical(spec)})
        saved, meta = restore(weights)
        require(json.loads(meta["config"]) == spec, "checkpoint configuration differs")
    require(
        all(torch.equal(v, saved.state_dict()[k]) for k, v in policy.state_dict().items()),
        "checkpoint tensors differ",
    )
    if not logged:
        snapshots[-1].update(weights=digest(weights), archive=digest(file))
        stage = log.with_suffix(".partial.jsonl")
        # The stage can only be replaced after the tensors and the complete
        # trajectory archive have passed exact comparisons against the refit.
        with stage.open("w") as stream:
            for row in snapshots:
                print(canonical(row), file=stream)
        stage.replace(log)
    print(
        prefix.name,
        steps,
        "refit" if logged else "fitted",
        round(snapshots[-1]["cpu"], 3),
        "CPU s",
        round(snapshots[-1]["wall"], 1),
        "wall s",
        flush=True,
    )


def historical(folder, seed, mode, data):
    """Compare everything except metadata, times and archive container bytes."""
    old_spec = original_configuration(seed, mode, 384, data)
    old = HOME / "results/strict/weights" / f"{mode}-{seed}"
    before, logs, obs = checked_run(old, old_spec)
    new_spec = configuration(seed, mode, 384, data)
    after, history, rec = checked_run(folder / "weights" / old.name, new_spec)
    exempt = {"cpu", "wall", "archive", "weights"}
    for x, y in zip(logs[1:], history[1:], strict=True):
        require(
            x.keys() == y.keys() and all(x[k] == y[k] for k in x.keys() - exempt), "different log"
        )
    require(obs.keys() == rec.keys() and all(np.array_equal(obs[k], rec[k]) for k in rec), "trace")
    require(
        all(torch.equal(v, after.state_dict()[k]) for k, v in before.state_dict().items()),
        "weights",
    )
    print(mode, seed, "historical optimization, traces and final tensors agree", flush=True)


def run(folder, *, smoke=False, history=False, refit=False, seeds=SEEDS):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = population()
    bank = load_bank(BANK)
    steps = 8 if smoke else 384
    run_seeds = SMOKE if smoke else (1009,) if history else seeds
    for seed in run_seeds:
        draw = schedule(seed, data["weights"], steps)
        dest = folder / "draws" / f"{seed}.npz"
        require(not refit or dest.is_file(), "missing schedule")
        write_npz(dest, **archive(draw, seed))
        for mode in MODES[:2] if history else MODES:
            run_one(folder, seed, mode, bank, data, draw, refit)
            if history:
                historical(folder, seed, mode, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--history", action="store_true", help="match the earlier 1009 runs")
    group.add_argument("--smoke", action="store_true", help="eight updates at excluded seed 907")
    group.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="shard the fixed runs")
    p.add_argument("--refit", action="store_true", help="repeat and compare the fits")
    a = p.parse_args()
    run(a.folder, smoke=a.smoke, history=a.history, refit=a.refit, seeds=a.seeds or SEEDS)
