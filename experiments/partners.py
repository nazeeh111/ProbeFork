"""A matched intervention on the joint distribution of policy gradients.

See PARTNERS.md. Duplicated episodes always have fresh action noise. Implement
the four possible choices of centered control with the same arithmetic graph.
All conditions share the same optimizer settings and trajectory sampler.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from . import stats
from .catalog import canonical
from .curriculum import digest, estimate, load_bank, settings
from .evaluate import eval_panel
from .merge import load, write_npz
from .provenance import REFERENCES, validate_ledger
from .train import journey, read_pairs, restore, scoring


# Every episode has two candidate controls, the first using reciprocal pairs.
# The cycle 1,2,3,0 changes just the partners assigned to right-arm episodes.
METHODS = {
    "conventional": (0.0, 0.0, 0.0, 0.0),
    "reciprocal": (1.0, 1.0, 1.0, 1.0),
    "cycle": (1.0, 0.0, 1.0, 0.0),
    "average": (0.5, 0.5, 0.5, 0.5),
}
STUDIES = (("optics", 3), ("optics", 4), ("stress-circuit", 3), ("stress-optics", 4))
OBSERVATIONS = ("left", "right")
METRICS = ("success", "tests", "margin", "realized")
DELTAS = (
    ("cycle", "reciprocal"),
    ("average", "reciprocal"),
    ("average", "cycle"),
    ("average", "conventional"),
    ("reciprocal", "conventional"),
    ("cycle", "conventional"),
)


def check(test, msg):
    if not test:
        raise ValueError(msg)


def centered_weights(reward, method, baseline, alpha=0.5):
    """Apply the baseline only. Minibatches consist of L1, R1, L2, R2 blocks."""
    if method not in METHODS or reward.ndim != 1 or len(reward) % 4 or not len(reward):
        raise ValueError("expected blocks of four returns and a known method")
    y = reward.reshape(-1, 4) - baseline
    w = y.new_tensor(METHODS[method])
    v = 1.0 - w if method != "conventional" else torch.zeros_like(w)
    return (y - alpha * (w * y[:, [1, 0, 3, 2]] + v * y[:, [3, 2, 1, 0]])).flatten()


def schedule(pairs, seed, cfg):
    """Fixed experimental exposure and randomized action sampling."""
    check(cfg["batch"] % 2 == 0 and pairs.shape == (1536, 2, 7), "bad paired cohort")
    rng = np.random.default_rng(seed + 68000000)
    batch = cfg["batch"] // 2
    for step in range(cfg["steps"]):
        h = cfg["horizons"][step % len(cfg["horizons"])]
        indices = rng.integers(len(pairs), size=batch)
        truth = rng.integers(16, size=batch, dtype=np.uint32)
        z = rng.gumbel(size=(h, batch * 4, pairs.shape[-1])).astype(np.float32)
        cols = pairs[indices][:, [0, 1, 0, 1]].reshape(batch * 4, -1)
        yield h, indices, cols, np.repeat(truth, 4), torch.from_numpy(z)


def exposure(digest, draw):
    h, ix, cols, truth, z = draw
    digest.update(bytes([h]))
    for arr in (ix, cols, truth, z.numpy()):
        digest.update(arr.tobytes())


def metadata(seed, method, cfg, bank_sha, pairs):
    return dict(
        method=method,
        seed=seed,
        optimizer="Adam",
        block=4,
        seed_offset=68000000,
        bank=bank_sha,
        steps=cfg["steps"],
        horizons=cfg["horizons"],
        systems=cfg["batch"] // 2,
        alpha=cfg["alpha"],
        lr=cfg["lr"],
        entropy=cfg["entropy"],
        clip=1.0,
        pairs=sha256(pairs.tobytes()).hexdigest(),
    )


def parameters(model):
    return torch.cat([p.grad.detach().flatten() for p in model.parameters()])


def checked_run(prefix, cfg):
    weight = prefix.with_suffix(".safetensors")
    runs = prefix.with_suffix(".npz")
    log = prefix.with_suffix(".jsonl")
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    first, last = rows[0], rows[-1]
    check(first == {"config": cfg}, f"wrong task for {prefix.name}")
    check(last["weights"] == digest(weight) and last["archive"] == digest(runs), "hash mismatch")
    check(
        [x["step"] for x in rows[1:]]
        == [i for i in range(1, cfg["steps"] + 1) if i == 1 or i % 32 == 0 or i == cfg["steps"]],
        "incomplete training",
    )
    model, meta = restore(weight)
    check(json.loads(meta["config"]) == cfg, "wrong model metadata")
    return model, rows, load(runs)


def fit(bank, bank_sha, pairs, seed, method, root, cfg, *, verify_steps=0):
    """Train once, or verify specified windows against the recorded trajectories."""
    prefix = root / "weights" / f"{method}-{seed}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    weight = prefix.with_suffix(".safetensors")
    archive = prefix.with_suffix(".npz")
    log = prefix.with_suffix(".jsonl")
    spec = metadata(seed, method, cfg, bank_sha, pairs)
    if log.exists():
        expected, raw, stored = checked_run(prefix, spec)
        if not verify_steps:
            print(prefix.name, "checked existing evidence", flush=True)
            return
    elif verify_steps:
        raise FileNotFoundError(log)
    model = scoring("smol", seed, bank)
    opt = torch.optim.Adam(model.parameters(), lr=spec["lr"])
    baselines = {h: 0.5 for h in spec["horizons"]}
    nr = spec["systems"]
    updates = verify_steps or spec["steps"]
    check(0 < updates <= spec["steps"], "invalid training window")
    series = dict(
        indices=np.empty((updates, nr), np.uint16),
        truth=np.empty((updates, nr), np.uint8),
        tests=np.full((updates, nr * 4, max(spec["horizons"])), -2, np.int8),
        reward=np.empty((updates, nr * 4), np.uint8),
    )
    schedule_hash = sha256()
    trace_hash = sha256()
    accum = np.zeros(7)
    history = [{"config": spec}]
    count = 0
    start, clock = time.process_time(), time.perf_counter()
    for k, draw in enumerate(schedule(pairs, seed, cfg)):
        h, ix, cols, truth, z = draw
        exposure(schedule_hash, draw)
        reward, lp, ent, actions, _ = journey(model, "smol", 16, cols, truth, h, z)
        baseline = baselines[h]
        y = centered_weights(reward, method, baseline, spec["alpha"])
        loss = -(y * lp + spec["entropy"] * ent).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), spec["clip"], error_if_nonfinite=True
        )
        if k == 0:
            series["gradient"] = parameters(model).numpy().copy()
        opt.step()
        series["indices"][k] = ix
        series["truth"][k] = truth[::4]
        series["tests"][k, :, :h] = actions
        series["reward"][k] = reward.numpy()
        trace_hash.update(actions.tobytes() + reward.numpy().tobytes())
        value = reward.mean().item()
        baselines[h] = 0.95 * baseline + 0.05 * value
        accum += [
            value,
            (actions >= 0).sum() / len(reward),
            ent.mean().item(),
            y.square().mean().item(),
            float(loss.detach()),
            norm.item(),
            float(norm > 1),
        ]
        count += 1
        i = k + 1
        if i == 1 or i % 32 == 0 or i == cfg["steps"]:
            rec = dict(
                zip(
                    ("reward", "tests", "entropy", "adv_ms", "loss", "norm", "clipped"),
                    (accum / count).tolist(),
                    strict=True,
                )
            )
            rec.update(
                step=i,
                window=count,
                exposure=schedule_hash.hexdigest(),
                trace=trace_hash.hexdigest(),
                episodes=i * 4 * nr,
            )
            if verify_steps:
                check(
                    all(raw[len(history)][j] == v for j, v in rec.items()), "learning curve changed"
                )
            rec.update(cpu=time.process_time() - start, wall=time.perf_counter() - clock)
            history.append(rec)
            count = 0
            accum.fill(0)
        if i == updates:
            break
    if verify_steps:
        for k, arr in series.items():
            actual = stored[k] if k == "gradient" else stored[k][:updates]
            check(np.array_equal(actual, arr), f"replay differs in {k}")
        if updates == cfg["steps"]:
            check(
                all(
                    torch.equal(z, expected.state_dict()[j]) for j, z in model.state_dict().items()
                ),
                "final weights differ",
            )
    else:
        # Incomplete writes leave no completed log. Accept them only if the
        # refitted arrays, tensors and metadata agree before writing the log.
        write_npz(archive, **series)
        if not weight.exists():
            save_file(model.state_dict(), str(weight), metadata={"config": canonical(spec)})
        saved, meta = restore(weight)
        check(
            json.loads(meta["config"]) == spec
            and all(torch.equal(z, saved.state_dict()[j]) for j, z in model.state_dict().items()),
            "round-trip changed the fitted policy",
        )
        history[-1].update(weights=digest(weight), archive=digest(archive))
        with log.open("x") as out:
            for row in history:
                print(canonical(row), file=out)
    print(
        prefix.name,
        updates,
        round(history[-1]["reward"], 4),
        round(history[-1]["cpu"], 3),
        "CPU s",
        round(history[-1]["wall"], 1),
        "wall s",
        flush=True,
    )


def check_trace(series, pairs, steps):
    """Vectorized terminal evidence reconstruction for all training decisions."""
    batch = series["indices"].shape[1]
    truth = series["truth"].reshape(-1).repeat(4).astype(np.uint32)
    cols = pairs[series["indices"].reshape(-1)][:, [0, 1, 0, 1]].reshape(-1, 7)
    moves = series["tests"].reshape(len(truth), -1)
    live = np.full(len(truth), 65535, np.uint32)
    stopped = np.zeros(len(truth), bool)
    for i, a in enumerate(moves.T):
        active = a >= 0
        unused = (np.asarray(steps) <= i).repeat(batch * 4)
        check(np.array_equal(unused, a == -2) and (a >= -2).all() and (a < 7).all(), "bad padding")
        check(not np.any(active & stopped), "acted after stopping")
        if np.any(a == -1):
            left = live[a == -1, None]
            cut = cols[a == -1] & left
            check(((cut == 0) | (cut == left)).all(), "stopped before resolution")
        stopped |= ~active
        index = np.flatnonzero(active)
        c = cols[index, a[index]]
        check(
            np.all((c & live[index]) > 0) and np.all((c & live[index]) != live[index]),
            "noninformative training action",
        )
        live[index] &= np.where(((c >> truth[index]) & 1).astype(bool), c, c ^ 65535)
    cuts = cols & live[:, None]
    reward = np.all((cuts == 0) | (cuts == live[:, None]), axis=1)
    check(np.array_equal(reward, series["reward"].reshape(-1)), "wrong training reward")
    return int(reward.sum())


def audit(bank, bank_sha, pairs, root, cfg, seeds):
    """Validate all training logs, exposures, raw returns and the averaging identity."""
    rows = []
    for seed in seeds:
        expected = {}
        steps = []
        columns = sha256()
        for i, draw in enumerate(schedule(pairs, seed, cfg), 1):
            h, ix, _, truth, _ = draw
            steps.append(h)
            exposure(columns, draw)
            if i == 1 or i % 32 == 0 or i == cfg["steps"]:
                expected[i] = columns.hexdigest()
        first = {}
        grad = {}
        for method in METHODS:
            prefix = root / "weights" / f"{method}-{seed}"
            spec = metadata(seed, method, cfg, bank_sha, pairs)
            _, log, s = checked_run(prefix, spec)
            check(
                s["tests"].shape == (cfg["steps"], 96, 4) and s["gradient"].shape == (28033,),
                "invalid task dimensions",
            )
            if first:
                for key in ("indices", "truth"):
                    check(np.array_equal(first[key], s[key]), "different training draw")
                for key in ("tests", "reward"):
                    check(np.array_equal(first[key][0], s[key][0]), "different initial path")
            else:
                first = s
            reproduced = sha256()
            draws = schedule(pairs, seed, cfg)
            prev = 0
            for row in log[1:]:
                for k in range(prev, row["step"]):
                    h, ix, _, truth, _ = next(draws)
                    check(
                        np.array_equal(s["indices"][k], ix)
                        and np.array_equal(s["truth"][k], truth[::4]),
                        "wrong exposure",
                    )
                    reproduced.update(
                        s["tests"][k, :, :h].astype(np.int16).tobytes()
                        + s["reward"][k].astype(np.float32).tobytes()
                    )
                prev = row["step"]
                check(
                    row["trace"] == reproduced.hexdigest() and row["exposure"] == expected[prev],
                    "path or draw mismatch",
                )
            solved = check_trace(s, pairs, steps)
            row = log[-1]
            rows.append(
                dict(
                    policy=method,
                    seed=seed,
                    episodes=row["episodes"],
                    steps=prev,
                    cpu=row["cpu"],
                    wall=row["wall"],
                    tests=int((s["tests"] >= 0).sum()),
                    successes=solved,
                    exposure=row["exposure"],
                    trace=row["trace"],
                    weights=row["weights"],
                    archive=row["archive"],
                )
            )
        # Compare the averaged pre-clip gradient with the algebraic average of
        # each design under the two exchanges of the left-hand trajectories.
        model = scoring("smol", seed, bank)
        h, _, cols, truth, z = next(schedule(pairs, seed, cfg))
        r, lp, ent, *_ = journey(model, "smol", 16, cols, truth, h, z)
        for method in METHODS:
            for swap in (False, True):
                order = torch.arange(len(r)).reshape(-1, 4)
                if swap:
                    order = order[:, [2, 1, 0, 3]]
                order = order.flatten()
                w = centered_weights(r[order], method, 0.5, cfg["alpha"])
                obj = -(w * lp[order] + cfg["entropy"] * ent[order]).mean()
                grads = torch.autograd.grad(obj, list(model.parameters()), retain_graph=True)
                grad[method, swap] = torch.cat([g.flatten().double() for g in grads])
        avg = grad["average", False]
        for method in ("cycle", "reciprocal"):
            residual = (grad[method, False] + grad[method, True]) / 2 - avg
            check(residual.norm() < 1e-5 * max(1.0, float(avg.norm())), "incorrect orbit mean")
            for row in rows[-len(METHODS) :]:
                row["error_" + method] = float(residual.norm()) / max(1.0, float(avg.norm()))
    return rows


def evaluation(root, original, cfg, bank_sha, pairs, seeds, *, read_only=False):
    models = []
    for seed in seeds:
        for method in METHODS:
            prefix = root / "weights" / f"{method}-{seed}"
            model, _, _ = checked_run(prefix, metadata(seed, method, cfg, bank_sha, pairs))
            models.append((f"{method}:{seed}", model, "smol"))
    for name, h in STUDIES:
        for side in OBSERVATIONS:
            fname = f"{name}-{h}-{side}.npz"
            ref = load(original / "paths" / fname)
            columns = ref["columns"]
            data = eval_panel(16, columns, h, models, seeds)
            for key in data:
                panel = (
                    data[key][: len(REFERENCES)]
                    if key in {"names", "traces", "live"}
                    else data[key]
                )
                check(
                    np.array_equal(
                        panel,
                        ref[key][: len(REFERENCES)]
                        if key in {"names", "traces", "live"}
                        else ref[key],
                    ),
                    f"main references changed in {key}",
                )
            path = root / "paths" / fname
            if read_only:
                check(path.is_file(), "missing evaluation panel")
            write_npz(path, **data, **{k: ref[k] for k in ("columns", "slot", "never", "ids")})
            print("checked", fname, len(models), "learned selectors", flush=True)


def tables(root, original, seeds):
    result = defaultdict(list)
    aggregate = {}
    for name, h in STUDIES:
        panels = []
        expected = [*REFERENCES, *[f"{m}:{s}" for s in seeds for m in METHODS]]
        for side in OBSERVATIONS:
            fname = f"{name}-{h}-{side}.npz"
            d = stats.read(root / "paths" / fname)
            ref = load(original / "paths" / fname)
            check(d["names"].tolist() == expected, "policy identity or order changed")
            for key in ("columns", "slot", "never", "ids", "q", "cell", "cost"):
                check(np.array_equal(d[key], ref[key]), "control population or oracle changed")
            panels.append(d)
        val = stats.avg(*(stats.outcomes(d) for d in panels))
        twin = stats.paired_metrics(*panels)
        group = val | twin | {"realized": val["success"] - twin["common"]}
        aggregate[name, h] = group
    aggregate["optics", "avg"] = stats.avg(aggregate["optics", 3], aggregate["optics", 4])
    names = np.asarray(expected)
    for (name, budget), metrics in aggregate.items():
        stats.summarize(result, name, budget, "study", names, metrics)
        index = stats.groups(names)
        for key in METRICS:
            for a, b in DELTAS:
                diff = metrics[key][index[a]] - metrics[key][index[b]]
                result["contrasts"].append(
                    dict(cohort=name, budget=budget, metric=key, a=a, b=b, **estimate([diff]))
                )
    check(len(result["contrasts"]) == 120, "incomplete contrasts")
    return result


def save_tables(root, rows, read_only):
    from .variance import write

    directory = root / "tables"
    if not read_only:
        directory.mkdir(parents=True, exist_ok=True)
    for name, values in rows.items():
        path = directory / (name + ".csv")
        if read_only:
            check(path.is_file(), "missing table")
        write(values, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("run", "train", "check", "tables"))
    p.add_argument("root", type=Path)
    p.add_argument("--original", type=Path, default=Path("results"))
    p.add_argument(
        "--refit", action="store_true", help="recompute every training update in check mode"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    validate_ledger(a.original)
    spec = settings()
    check(
        spec["steps"] == 384
        and spec["batch"] == 48
        and spec["horizons"] == [3, 4]
        and spec["alpha"] == 0.5
        and spec["lr"] == spec["entropy"] == 0.005,
        "unexpected protocol",
    )
    check(not a.refit or a.job == "check", "--refit requires the check command")
    seeds = spec["seeds"]
    bank_file = a.original / "models" / "smol-bank.npz"
    bank_sha = digest(bank_file)
    bank = load_bank(bank_file)
    n, pairs = read_pairs(a.original / "datasets" / "matched.jsonl.gz")
    check(n == 16 and len(seeds) == len(set(seeds)) == 12, "bad population or seed set")
    if a.job != "tables":
        if a.job != "check":
            for seed in seeds:
                for method in METHODS:
                    fit(bank, bank_sha, pairs, seed, method, a.root, spec)
        runs = audit(bank, bank_sha, pairs, a.root, spec, seeds)
        save_tables(a.root, dict(training=runs), a.job == "check")
        if a.job == "train":
            return
        window = 384 if a.refit else 32
        for seed in seeds:
            for method in METHODS:
                fit(bank, bank_sha, pairs, seed, method, a.root, spec, verify_steps=window)
        evaluation(a.root, a.original, spec, bank_sha, pairs, seeds, read_only=a.job == "check")
    result = tables(a.root, a.original, seeds)
    save_tables(a.root, result, a.job in ("check", "tables"))
    print("verified", len(result["contrasts"]), "descriptive comparisons")


if __name__ == "__main__":
    main()
