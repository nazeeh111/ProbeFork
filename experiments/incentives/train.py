"""Assign terminal evidence to experiment choices while grading the actual reports.

See PROTOCOL.md. The original signed controls must match every sampled
observation and each recorded checkpoint from the separate joint study.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.joint import study
from tools.joint.basis_train import basis
from tools.joint.policy import Agent, interact
from tools.joint.train import draw_batches, reward
from tools.joint.study import BATCH, BUDGETS, SEEDS, STEPS, LR, digest, arrays, archive, require
from .data import MODES, plan


def evidence(table, queries, observations):
    """Pure posterior? Recompute solely from the trusted experimental record."""
    values = table.gather(2, queries[:, None].expand(-1, table.size(1), -1))
    live = (values == observations[:, None]).all(-1)
    observed = table.bool()
    hi = (live[:, :, None] & observed).any(1)
    lo = (live[:, :, None] & ~observed).any(1)
    if not live.any(1).all():
        raise ValueError("empty posterior under the study model")
    return (~(hi & lo).any(1)).to(torch.int8)


def credit(condition, signed, resolved, n):
    """Detached per-arm multipliers for the two independent parameter blocks."""
    with torch.no_grad():
        reporter = signed.double() + 1
        own = resolved.double()
        other = own.view(-1, 2).flip(1).flatten()
        tie = reporter / (2 * n)
        selector = {
            "signed": reporter,
            "priority": own + tie,
            "peer": other + tie,
            "paired": own - other + tie,
            "evidence": own,
        }[condition]
    return selector, reporter


def control(seed, reader):
    root = study.HERE / "evidence"
    if reader == "basis":
        root = root / "basis"
    f = root / "training" / f"{reader}-{seed}.json"
    record = json.loads(f.read_text())
    require(digest(f.with_suffix(".npz")) == record["archive"], "reference training changed")
    return record, arrays(f.with_suffix(".npz"))


def config(mode, seed, steps):
    return dict(
        mode=mode,
        seed=seed,
        n=16,
        width=7,
        parameters=22,
        steps=steps,
        batch=BATCH,
        lr=LR,
        horizons=list(BUDGETS),
        grad_clip=1.0,
        training=study.DIGESTS["matched"],
        protocol=plan(),
        code=digest(Path(__file__)),
    )


def validate(log, record, mode, seed, steps):
    """Check controls and draw identity without trusting any timing claims."""
    reader, condition = mode.split("-")
    prior, release = control(seed, reader)
    require(log["config"] == config(mode, seed, steps), "incorrect log identity")
    require(log["initial"] == prior["initial"], "initialization changed")
    fields = release.keys() if condition == "signed" else ("systems", "truth")
    for k in fields:
        require(np.array_equal(record[k], release[k][:steps]), f"{k} drifted on {mode}-{seed}")
    require(
        log["progress"][-1]["step"] == steps
        and log["progress"][-1]["parameters"] == log["weights"],
        "incomplete optimization",
    )
    windows = {row["step"]: row for row in prior["progress"] if row["step"] <= steps}
    check = {row["step"]: row for row in log["progress"]}
    require(set(check) == set(windows) | {steps}, "missing window")
    for step, r in windows.items():
        q = check[step]
        require(r["draws"] == q["draws"] and r["base_draws"] == q["base_draws"], "draw schedule")
        if condition == "signed":
            require(r["parameters"] == q["parameters"] and r["trace"] == q["trace"], "signed drift")
    if steps == STEPS and condition == "signed":
        require(prior["weights"] == log["weights"], "control mismatch")


def fit(folder, seed, mode, n, pairs, *, steps=STEPS, refit=False):
    reader, condition = mode.split("-")
    require(n == 16 and mode in MODES and seed in SEEDS, "study roster")
    path = folder / "training" / f"{mode}-{seed}.json"
    raw = path.with_suffix(".npz")
    if path.exists():
        prior = json.loads(path.read_text())
        require(digest(raw) == prior["archive"], "training archive changed")
        validate(prior, arrays(raw), mode, seed, steps)
        if not refit:
            print(mode, seed, "verified", flush=True)
            return prior
    actor = Agent(seed)
    initial = actor.weights()
    transform = basis() if reader == "basis" else torch.eye(7, dtype=torch.float64)
    q = torch.nn.Parameter(torch.zeros(7, dtype=torch.float64))
    acq = [actor.temperatures, actor.scales]
    report = [actor.membership, actor.verdict]
    free = acq + [actor.membership, q]
    optimizer = torch.optim.Adam(free, lr=LR, foreach=False)
    batch = 2 * BATCH
    record = dict(
        systems=np.empty((steps, BATCH), np.uint16),
        truth=np.empty((steps, BATCH), np.uint8),
        purchase=np.full((steps, batch, 4), 255, np.uint8),
        masks=np.empty((steps, batch), np.uint16),
        claims=np.empty((steps, batch), np.uint8),
        reward=np.empty((steps, batch), np.int8),
        available=np.empty((steps, batch), np.int8),
    )
    base_draws, full_draws, trace, feedback = sha256(), sha256(), sha256(), sha256()
    progress = []
    wall, cpu = time.perf_counter(), time.process_time()
    for j, (ix, cols, hidden, h, shake, shuffle, noise) in enumerate(
        draw_batches(seed, n, pairs, steps=steps)
    ):
        event = ix.tobytes() + hidden.tobytes() + shake.numpy().tobytes() + shuffle.tobytes()
        base_draws.update(event)
        full_draws.update(
            event
            + cols.tobytes()
            + noise.inclusion.numpy().tobytes()
            + noise.verdict.numpy().tobytes()
        )
        table = torch.from_numpy(study.matrix(cols, n))
        play = interact(actor, table, torch.from_numpy(hidden.astype(np.int64)), h, "count", noise)
        r = reward(table, play.tests, play.readings, play.members, play.choice)
        available = evidence(table, play.tests, play.readings)
        require(torch.all((r < 0) | (available == r)).item(), "contradictory terminal signals")
        a, v = credit(condition, r, available, n)
        record["systems"][j] = ix
        record["truth"][j] = hidden[::2]
        record["purchase"][j, :, :h] = (play.tests + 128 * play.readings.long()).numpy()
        record["claims"][j] = play.choice.numpy()
        record["masks"][j] = study.encode(play.members.numpy())
        record["reward"][j] = r.numpy()
        record["available"][j] = available.numpy()
        for k in ("purchase", "claims", "masks", "reward"):
            trace.update(record[k][j].tobytes())
        feedback.update(available.numpy().tobytes() + a.numpy().tobytes() + v.numpy().tobytes())
        # Report features depend only on discrete samples. Autodiff therefore
        # selects disjoint score terms even though log_probability is summed.
        optimizer.zero_grad(set_to_none=True)
        da = torch.autograd.grad(-(a * play.log_probability).mean(), acq, retain_graph=True)
        dv = torch.autograd.grad(-(v * play.log_probability).mean(), report)
        acq[0].grad, acq[1].grad = da
        actor.membership.grad = dv[0]
        q.grad = transform.T @ dv[1]
        torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            actor.verdict.copy_(transform @ q)
        step = j + 1
        if step == 1 or step % 32 == 0 or step == steps:
            recent = record["reward"][:step]
            progress.append(
                dict(
                    step=step,
                    episodes=batch * step,
                    trace=trace.hexdigest(),
                    feedback=feedback.hexdigest(),
                    base_draws=base_draws.hexdigest(),
                    draws=full_draws.hexdigest(),
                    parameters=actor.weights(),
                    coordinates=q.detach().tolist(),
                    positives=int((recent == 1).sum()),
                    valid=int((recent >= 0).sum()),
                    reward_total=int(recent.sum()),
                    available=int(record["available"][:step].sum()),
                )
            )
    timing = dict(cpu=time.process_time() - cpu, wall=time.perf_counter() - wall)
    out = dict(
        config=config(mode, seed, steps),
        initial=initial,
        weights=actor.weights(),
        progress=progress,
        seconds=timing,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    validate(out, record, mode, seed, steps)
    archive(raw, **record)
    out["archive"] = digest(raw)
    if path.exists():
        out["seconds"] = prior["seconds"]
    study.emit(path, study.json_text(out))
    print(
        mode,
        seed,
        steps,
        "verified",
        "CPU",
        round(timing["cpu"], 2),
        "wall",
        round(timing["wall"], 2),
        flush=True,
    )
    return out


def run(folder, *, refit=False, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n, pairs = study.panels("matched")
    roster = SEEDS[:1] if smoke else SEEDS
    for seed in roster:
        for mode in MODES:
            fit(folder, seed, mode, n, pairs, steps=8 if smoke else STEPS, refit=refit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--refit", action="store_true", help="recompute every training update")
    p.add_argument(
        "--smoke", action="store_true", help="run eight diagnostic updates per condition"
    )
    args = p.parse_args()
    run(args.folder, refit=args.refit, smoke=args.smoke)
