"""Train supplemental policies with the same episodes and reward as the main run.

An experiment supplies a deterministic factory(seed) returning a torch module
that scores [batch, tests, features] with an informative-action mask. Only
parameters or persistent buffers enter each safetensors file. Callers must
freeze and preserve their own inputs to the factory (e.g. a prefix bank).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from .catalog import canonical
from .train import journey, schedule


def by_horizon(seed,n,pairs,batch,steps,horizons):
    """Accept one shared pool or one equally sized pool per horizon.

    Use the original random schedule. Only the source of the selected columns
    depends on the horizon. Keep exposures paired across all treatments.
    """
    if pairs.ndim==3:
        yield from schedule(seed,n,pairs,batch,steps,horizons)
        return
    if pairs.ndim!=4 or pairs.shape[0]!=len(horizons) or pairs.shape[2]!=2:
        raise ValueError("expected [horizons, systems, arms, tests]")
    for step,draw in enumerate(schedule(seed,n,pairs[0],batch,steps,horizons)):
        ix,_,truth,h,z,partners,shift=draw
        cols=pairs[step%len(horizons),ix].reshape(2*batch,-1)
        yield ix,cols,truth,h,z,partners,shift


def fit(factory, label, seed, paired, n, pairs, out, settings, *, source=""):
    mode = "paired" if paired else "standard"
    name = f"{label}-{mode}-{seed}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt, log = out/(name + ".safetensors"), out/(name + ".jsonl")
    actor = factory(seed)
    steps, batch = settings["steps"], settings["batch"]
    horizons = settings["horizons"]
    coeff = settings["alpha"] if paired else 0.0
    reg, lr = settings["entropy"], settings["lr"]
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    config = dict(seed=seed, method=mode, label=label, steps=steps, batch=batch,
                  horizons=horizons, alpha=coeff, entropy=reg, lr=lr, n=n, source=source,
                  params=sum(p.numel() for p in actor.parameters() if p.requires_grad),
                  tables=hashlib.sha256(pairs.tobytes()).hexdigest())
    if ckpt.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        if rows[0] != {"config":config} or rows[-1]["step"] != steps:
            raise ValueError(f"incompatible run {name}")
        if rows[-1]["sha256"] != hashlib.sha256(ckpt.read_bytes()).hexdigest():
            raise ValueError("checkpoint mismatch")
        actor.load_state_dict(load_file(str(ckpt)))
        print(name, "previous output verified", flush=True)
        return actor.eval()
    baseline = {h:0.5 for h in horizons}
    exposure, trace = hashlib.sha256(), hashlib.sha256()
    # Index streams are common across contexts. The actual panels must also
    # match the assigned horizon, including after the first logged gradient.
    panels = hashlib.sha256() if pairs.ndim == 4 else None
    clock, cpu = time.perf_counter(), time.process_time()
    accum = np.zeros(6)
    count = 0
    with log.open("x") as f:
        print(canonical(dict(config=config)), file=f)
        for step,(ix,cols,truth,h,z,partners,shift) in enumerate(
            by_horizon(seed,n,pairs,batch,steps,horizons),1):
            exposure.update(ix.tobytes() + truth.tobytes() + z.numpy().tobytes() + shift.tobytes())
            if panels is not None:
                panels.update(bytes([h]) + cols.astype("<u4", copy=False).tobytes())
            outcome, logp, entropy, actions, _ = journey(actor, mode, n, cols, truth, h, z)
            trace.update(actions.tobytes() + outcome.numpy().tobytes())
            centered = outcome - baseline[h]
            weight = centered - coeff * centered[partners]
            loss = -(weight * logp + reg * entropy).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            reward = outcome.mean().item()
            baseline[h] = .95 * baseline[h] + .05 * reward
            accum += [reward, (actions >= 0).sum()/len(outcome), entropy.mean().item(),
                      loss.item(), grad.item(), weight.square().mean().item()]
            count += 1
            if step == 1 or step % 32 == 0 or step == steps:
                info = dict(zip(("reward","tests","entropy","loss","grad_norm","adv_ms"),
                                (accum/count).tolist(),strict=True))
                info.update(step=step,window=count,episodes=2*batch*step,trace=trace.hexdigest(),
                            exposure=exposure.hexdigest(), wall_s=time.perf_counter()-clock,
                            cpu_s=time.process_time()-cpu)
                if panels is not None:
                    info["panels"] = panels.hexdigest()
                if step == 1:
                    info["grad"] = hashlib.sha256(b"".join(
                        p.grad.numpy().tobytes() for p in actor.parameters() if p.grad is not None
                    )).hexdigest()
                if step == steps:
                    tmp = ckpt.with_suffix(".pending")
                    save_file(actor.state_dict(),str(tmp),metadata={"config":canonical(config)})
                    copy = factory(seed)
                    copy.load_state_dict(load_file(str(tmp)))
                    if any(not torch.equal(p,q) for p,q in zip(actor.parameters(),copy.parameters(),strict=True)):
                        raise AssertionError("checkpoint changed")
                    info["sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
                    tmp.rename(ckpt)
                print(canonical(info),file=f,flush=True)
                accum.fill(0)
                count = 0
    print(name, round(info["reward"],4), "entropy", round(info["entropy"],3),
          "CPU", round(info["cpu_s"],1), "wall", round(info["wall_s"],1),flush=True)
    return actor.eval()


def fit_twins(factory, label, seed, n, pairs, out, settings, *, source=""):
    """Check exposure hashes, initial actions and intervention on the first batch."""
    logs = []
    for is_paired in [True, False]:
        fit(factory, label, seed, is_paired, n, pairs, out, settings,source=source)
        mode = "paired" if is_paired else "standard"
        path = Path(out)/f"{label}-{mode}-{seed}.jsonl"
        logs.append([json.loads(line) for line in path.read_text().splitlines()[1:]])
    a, b = logs
    if ([r["exposure"] for r in a] != [r["exposure"] for r in b] or
        a[0]["trace"] != b[0]["trace"]):
        raise AssertionError("methods saw different tasks, truths or action noise")
    if a[0]["grad"] == b[0]["grad"]:
        raise AssertionError("first gradients unexpectedly identical")
