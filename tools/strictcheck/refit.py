"""Independent optimizer and outcome replay for the strict-match study.

Use the same CPU PyTorch library as the study. Sensor geometry is rebuilt
on sets of complete response words. The policy evaluation is the separate
Python implementation used for the context audit. Training and evaluation
never import a study module or native kernel.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch

from tools import check_census as census
from tools import check_contexts as checks

from . import population, records
from .population import FOLDER, MODES, SEEDS, digest, require
from .records import COLUMNS

METRICS = ("reward", "multiplier_ms", "adjacent_product", "entropy", "loss", "norm", "clipped")


@lru_cache(maxsize=131072)
def sensors(s, h):
    """Look up an unpermuted five-by-34 feature matrix by current support."""
    blank = bytes(34 * 4)
    return b"".join(
        census.encoded(census.action_key(16, h, s & c, s & ~c)) if 0 < s & c < s else blank
        for c in census.COLUMNS
    )


def episodes(policy, states, noise, limited):
    """Recompute each chosen test with only the current support and private noise."""
    live, word, perm = states
    moves = np.full((96, 3), -1, dtype="i1")
    score = entropy = 0.0
    for t, z in enumerate(noise):
        packed = b"".join(sensors(s, 3 - t) for s in live.tolist())
        canonical = np.frombuffer(packed, dtype="<f4").reshape(96, 5, 34)
        inputs = canonical[np.arange(96)[:, None], perm]
        legal = inputs[:, :, 0] > 0
        resolved = (live & (live - 1)) == 0
        require(np.array_equal(resolved, ~legal.any(axis=1)), "invalid feature mask")
        # Padding inactive examples with a single logit makes their score
        # and entropy zero. Features of masked actions are immaterial.
        legal[resolved, 0] = True
        if limited:
            inputs[:, :, 20:32] = 0
        logits = checks.logits(policy, torch.from_numpy(inputs), legal)
        j = np.argmax(logits.detach().numpy() + z, axis=1)
        lp = logits.log_softmax(1)
        entropy = entropy - (lp.exp() * lp).sum(1)
        score = score + lp.gather(1, torch.from_numpy(j[:, None])).squeeze(1)
        moves[~resolved, t] = j[~resolved]
        # Only now obtain answers for these actions from the withheld words.
        axis = perm[np.arange(96), j]
        test = COLUMNS[axis]
        live = live & np.where((word >> axis) & 1, test, ~test)
    return moves, torch.from_numpy((np.bitwise_count(live) == 1).astype("f4")), score, entropy


def repeat(seed, mode, bank, states, noise, observed, reports, saved):
    net = checks.actor(seed, bank)
    trainable = list(net.parameters())
    require(sum(t.numel() for t in trainable) == 28033, "unmatched parameter counts")
    adam = torch.optim.Adam(trainable, lr=0.005)
    paired = mode in {"paired", "restricted"}
    baseline = 0.5
    window = []
    for i, eps in enumerate(noise):
        info = f"{mode}-{seed} step {i + 1}"
        batch = tuple(row[i] for row in states)
        moves, r, lp, ent = episodes(net, batch, eps, mode == "restricted")
        require(np.array_equal(moves, observed["tests"][i]), info + " policy decisions")
        require(np.array_equal(r.numpy(), observed["reward"][i]), info + " evidence")
        shifted = r - baseline
        opposite = shifted[torch.arange(96) ^ 1]
        multiplier = shifted - 0.5 * opposite if paired else shifted
        require(np.array_equal(multiplier.numpy(), observed["multiplier"][i]), info + " multiplier")
        loss = -(multiplier * lp + 0.005 * ent).mean()
        net.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        if i == 0:
            grad = torch.nn.utils.parameters_to_vector([p.grad for p in trainable]).numpy()
            require(np.array_equal(grad, observed["gradient"]), info + " gradient")
        adam.step()
        mean = r.mean().item()
        baseline = 0.95 * baseline + 0.05 * mean
        window.append(
            (
                mean,
                multiplier.square().mean().item(),
                (opposite * shifted).mean().item(),
                ent.mean().item(),
                loss.item(),
                norm.item(),
                float(norm > 1),
            )
        )
        if i + 1 in reports:
            require(
                np.array_equal(np.mean(window, 0), [reports[i + 1][k] for k in METRICS]),
                info + " learning curve",
            )
            window.clear()
    require(
        all(np.array_equal(t.numpy(), saved[k]) for k, t in net.state_dict().items()),
        f"{mode}-{seed} trained tensors",
    )


def replay(folder, *, pilot=False, cache=None, available=False):
    checks.load_numeric(strict=True)
    bank = records.bank()
    data, words = population.training_population(folder)
    stages = 8 if pilot else 384
    jobs = []
    if cache is not None:
        cache.mkdir(exist_ok=True, parents=True)
    checker = {
        Path(p).name: digest(Path(p))
        for p in [__file__, population.__file__, records.__file__, census.__file__, checks.__file__]
    }
    build = dict(
        programs=checker,
        numpy=np.__version__,
        torch=str(torch.__version__),
        population=digest(folder / "population.npz"),
        bank=checks.BANK_HASH,
        protocol=population.PROTOCOL,
    )
    summary = dict(build=build, runs=jobs, complete=False)
    for seed in (907,) if pilot else SEEDS:
        draws_file = folder / "draws" / f"{seed}.npz"
        if available and not draws_file.is_file():
            return summary
        rng = records.schedule(folder, data["weights"], seed, stages)
        for mode in MODES:
            key = f"{mode}-{seed}"
            if available and not (folder / "weights" / f"{key}.jsonl").is_file():
                return summary
            obs, logs, state, pins = records.read(folder, seed, mode, stages, data, bank)
            pins[draws_file.name] = digest(draws_file)
            receipt = None if cache is None else cache / f"{key}.json"
            if receipt is not None and receipt.is_file():
                found = checks.decode(receipt.read_bytes())
                require(
                    found["build"] == build and found["run"]["inputs"] == pins,
                    f"stale local cache for {key}",
                )
                jobs.append(found["run"])
                continue
            start, cpu = monotonic(), process_time()
            draws, public = records.stream(data, words, rng, mode)
            result = records.evidence(mode, draws, public, obs, logs)
            repeat(seed, mode, bank, public, draws[-1], obs, logs, state)
            job = dict(seed=seed, mode=mode, inputs=pins, **result)
            if receipt is not None:
                with receipt.open("x", encoding="utf-8") as stream:
                    print(json.dumps(dict(build=build, run=job), sort_keys=True), file=stream)
            jobs.append(job)
            print(
                f"{key} verified in {process_time() - cpu:.3f} CPU s, {monotonic() - start:.2f} wall s",
                file=sys.stderr,
                flush=True,
            )
        per_seed = jobs[-5:]
        related = [
            r["exposure"] for r in per_seed if r["mode"] in {"paired", "together", "restricted"}
        ]
        require(
            len(set(related)) == 1 and len({r["exposure"] for r in per_seed}) == 3,
            "exposure controls",
        )
    summary.update(
        complete=True,
        totals={
            name: sum(r[name] for r in jobs)
            for name in ("episodes", "measurements", "successes", "steps")
        },
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument(
        "--pilot", action="store_true", help="the separate eight-update development case"
    )
    p.add_argument("--cache", type=Path, help="reuse trusted, locally produced per-model receipts")
    p.add_argument(
        "--available", action="store_true", help="stop at first missing fit with complete=false"
    )
    args = p.parse_args()
    report = replay(args.folder, pilot=args.pilot, cache=args.cache, available=args.available)
    print(json.dumps(report, indent=2, sort_keys=True))
