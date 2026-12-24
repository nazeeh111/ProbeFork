"""Paired gradient differences at frozen policies. See VARIANCE.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (3, 4)
GROUPS = ("smol_init", "smol", "smol_standard")
PARTNERS = ("paired", "shuffled")
COUNT = 64
PILOT = 16
BATCH = 48
STEMS = json.loads((ROOT / "experiments/run.json").read_text())["seeds"]


def flatten(loss, params, keep):
    import torch

    gradients = torch.autograd.grad(loss, params, retain_graph=keep)
    return torch.cat([g.detach().flatten().double() for g in gradients])


def gradient(model, batch, baseline, check=False):
    """Return G and the two distinct W terms in G-alpha*W, with losses minimized."""
    import torch
    from .train import journey

    ix, cols, truth, h, z, matched, shuffled = batch
    r, lp, ent, actions, _ = journey(model, "smol", 16, cols, truth, h, z)
    y = r - baseline
    parameters = [p for p in model.parameters() if p.requires_grad]
    g = flatten(-(lp * y + 0.005 * ent).mean(), parameters, True)
    if g.numel() != 28033:
        raise ValueError("gradient does not include the full selector")
    controls, errors, stats = [], [], []
    for k, perm in enumerate((matched, shuffled)):
        w = flatten(-(lp * y[perm]).mean(), parameters, check or k == 0)
        controls.append(w)
        diff = g - 0.5 * w
        stats.append([float((y * y[perm]).mean()), float(diff.norm())])
        if check:
            direct = flatten(-(lp * (y - 0.5 * y[perm]) + 0.005 * ent).mean(), parameters, k == 0)
            err = float((direct - diff).norm()) / max(float(direct.norm()), 1e-12)
            if err > 1e-4:
                raise ValueError("reconstructed gradient exceeds relative norm tolerance")
            errors.append(err)
    digest = hashlib.sha256(
        ix.tobytes()
        + truth.tobytes()
        + z.numpy().tobytes()
        + shuffled.tobytes()
        + actions.tobytes()
        + r.numpy().tobytes()
    ).hexdigest()
    return (
        torch.stack([g, *controls]).numpy(),
        [r.mean().item(), float(g.norm()), *sum(stats, [])],
        errors,
        digest,
    )


def calibrate(model, pairs, h):
    """Return the separate pilot measurements, not an in-sample batch baseline."""
    import torch
    from .train import journey, schedule

    stats = []
    with torch.no_grad():
        for _, cols, truth, _, z, *_ in schedule(67001000 + h, 16, pairs, BATCH, PILOT, (h,)):
            r = journey(model, "smol", 16, cols, truth, h, z)[0]
            stats.append(int(r.sum()))
    return np.array(stats, np.int32)


def measure(label, model, data, h):
    from .train import schedule

    initial = label.startswith("smol_init:")
    pilot = np.array([], np.int32) if initial else calibrate(model, data, h)
    baseline = 0.5 if initial else float(pilot.mean() / (BATCH * 2))
    gram, metrics, errors, traces = [], [], [], []
    for k, draw in enumerate(schedule(67002000 + h, 16, data, BATCH, COUNT * 2, (h,))):
        current, info, err, signature = gradient(model, draw, baseline, check=k == 0)
        if k % 2:
            delta = current - previous
            gram.append((delta @ delta.T) * 0.5)
        else:
            previous = current
        metrics.append(info)
        errors.extend(err)
        traces.append(signature)
    return dict(
        policy=np.array(label),
        h=np.array(h),
        pilot=pilot,
        baseline=np.array(baseline),
        gram=np.stack(gram),
        metrics=np.array(metrics),
        direct_error=np.array(errors),
        traces=np.array(traces),
    )


def expected_name(name, h):
    return name.replace(":", "-") + f"-{h}.npz"


def collect(folder, seeds, original):
    import torch
    from .evaluate import load_agents
    from .merge import write_npz
    from .train import read_pairs
    from .provenance import validate_ledger

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    validate_ledger(original)
    n, pairs = read_pairs(original / "datasets/matched.jsonl.gz")
    if n != 16 or pairs.shape != (1536, 2, 7):
        raise ValueError("wrong matched training pool")
    for seed in seeds:
        models = load_agents(original / "weights", ["smol", "smol_standard"], [seed])
        for name, model, _ in models:
            if name.split(":")[0] not in GROUPS:
                continue
            for h in HORIZONS:
                path = folder / "draws" / expected_name(name, h)
                if path.exists():
                    validate(path, name, h)
                    print("verified existing", name, h, flush=True)
                    continue
                start, cpu = time.monotonic(), time.process_time()
                data = measure(name, model, pairs, h)
                write_npz(path, **data)
                validate(path, name, h)
                print(
                    name,
                    h,
                    "CPU",
                    round(time.process_time() - cpu, 2),
                    "wall",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


def validate(path, name, h):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if d["policy"].item() != name or d["h"].item() != h:
        raise ValueError(f"mislabeled draws {path}")
    initial = name.startswith("smol_init:")
    p = d["pilot"]
    if (
        p.shape != ((0,) if initial else (PILOT,))
        or p.dtype != np.int32
        or np.any((p < 0) | (p > 2 * BATCH))
    ):
        raise ValueError("bad calibration sample")
    b = 0.5 if initial else float(p.mean() / (2 * BATCH))
    g = d["gram"]
    info = d["metrics"]
    if (
        d["baseline"].item() != b
        or g.shape != (COUNT, 3, 3)
        or info.shape != (2 * COUNT, 6)
        or d["traces"].shape != (2 * COUNT,)
        or len(set(d["traces"].tolist())) != 2 * COUNT
        or d["direct_error"].shape != (2,)
        or np.max(d["direct_error"]) > 1e-4
        or not all(np.isfinite(d[k]).all() for k in ("direct_error", "gram", "metrics"))
        or not np.allclose(g, g.transpose(0, 2, 1))
        or np.linalg.eigvalsh(g).min() < -1e-8
    ):
        raise ValueError("incomplete or inconsistent moments")
    for j, v in enumerate(([1, 0, 0], [1, -0.5, 0], [1, 0, -0.5])):
        observed = np.sqrt(np.maximum(0, 2 * (v @ g @ v)))
        s = info[:, 2 * j + 1].reshape(-1, 2)
        if np.any(observed + 1e-7 < np.abs(s[:, 0] - s[:, 1])) or np.any(
            observed > s.sum(1) + 1e-7
        ):
            raise ValueError("inconsistent minibatch gradient norms")
    return d


def bootstrap_gram(g, draws=10000):
    """Independently resample optimizer seeds and minibatch pairs per horizon."""
    shape = g.shape
    if shape[:3] != (len(STEMS), 2, COUNT):
        raise ValueError("incomplete factorial panel")
    rng = np.random.default_rng(67003000)

    def weights(n):
        ix = rng.integers(n, size=(draws, n))
        offsets = np.arange(draws)[:, None] * n
        return np.bincount((ix + offsets).ravel(), minlength=n * draws).reshape(draws, n) / n

    seed = weights(shape[0])
    out = []
    for i in range(2):
        samples = weights(COUNT)
        out.append(np.einsum("bi,ijxy,bj->bxy", seed, g[:, i], samples, optimize=True))
    return np.stack(out, axis=1)


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def write(rows, target):
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = s.getvalue().encode()
    if target.exists() and target.read_bytes() != data:
        raise ValueError(f"inconsistent table at {target}")
    if not target.exists():
        target.write_bytes(data)


def summarize(folder):
    results, detail = [], []
    for family in GROUPS:
        samples = []
        for seed in STEMS:
            label = f"{family}:{seed}"
            rows = []
            for h in HORIZONS:
                z = validate(folder / "draws" / expected_name(label, h), label, h)
                rows.append(z["gram"])
                info = z["metrics"]
                v = z["gram"].mean(axis=0)
                detail.append(
                    dict(
                        policy=family,
                        seed=seed,
                        horizon=h,
                        baseline=float(z["baseline"]),
                        mean_return=info[:, 0].mean(),
                        max_grad_error=z["direct_error"].max(),
                        paired_product=info[:, 2].mean(),
                        shuffled_product=info[:, 4].mean(),
                        clip_standard=(info[:, 1] > 1).mean(),
                        clip_paired=(info[:, 3] > 1).mean(),
                        clip_shuffled=(info[:, 5] > 1).mean(),
                        a=v[0, 0],
                        b_pair=v[0, 1],
                        c_pair=v[1, 1],
                        b_shift=v[0, 2],
                        c_shift=v[2, 2],
                    )
                )
            samples.append(rows)
        g = np.array(samples)
        boot = bootstrap_gram(g)
        for k, h in enumerate((*HORIZONS, "equal")):
            m, d = (
                (g[:, k].mean((0, 1)), boot[:, k]) if k < 2 else (g.mean((0, 1, 2)), boot.mean(1))
            )
            for j, key in enumerate(PARTNERS, 1):
                a, b, c = m[0, 0], m[0, j], m[j, j]
                if min(a, c) <= 0:
                    raise ValueError("degenerate variance")
                lo, hi = interval((0.25 * d[:, j, j] - d[:, 0, j]) / d[:, 0, 0])
                l, hc = interval(d[:, 0, j] / d[:, j, j])
                results.append(
                    dict(
                        policy=family,
                        horizon=h,
                        partner=key,
                        a=a,
                        b=b,
                        c=c,
                        relative_change=(0.25 * c - b) / a,
                        lo=lo,
                        hi=hi,
                        coefficient=b / c,
                        coefficient_lo=l,
                        coefficient_hi=hc,
                    )
                )
    write(detail, folder / "seeds.csv")
    write(results, folder / "variance.csv")
    print(f"Checked {len(detail)} panels, {len(detail) * 2 * COUNT} gradient samples.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--original", type=Path, default=ROOT / "results")
    p.add_argument("--seeds", type=int, nargs="+", choices=STEMS)
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    if not args.tables_only:
        collect(args.folder, args.seeds or STEMS, args.original)
    if not args.seeds:
        summarize(args.folder)


if __name__ == "__main__":
    main()
