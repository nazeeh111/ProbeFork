"""Check complete gradient archives and reproduce the crossed bootstrap.

The fast path requires only NumPy. Supply --replay with a directory made by
tools.gradcheck.replay for trajectory and full gradient comparisons. --seeds
checks a subset of panels and deliberately skips published summary tables.
--compare-bootstrap additionally compares every literal resample with the
experiment's weighted implementation after independent sample construction.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FAMILIES = ("smol", "smol_init", "smol_standard")
LEDGER = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def ratio(u, v):
    """Maximum absolute discrepancy divided by the magnitude of v."""
    return float(np.max(np.abs(u - v) / np.maximum(1e-12, np.abs(v))))


def read_panel(source, model, seed, horizon):
    initial = model == "smol_init"
    with np.load(source, allow_pickle=False) as raw:
        check(len(raw.files) == 8, f"archive fields {source}")
        z = dict(raw)
    check(z["policy"].item() == f"{model}:{seed}" and z["h"].item() == horizon, "bad role")
    check(z["traces"].shape == (128,) and len(set(z["traces"])) == 128, "duplicate draws")
    check(all(re.fullmatch("[a-f0-9]{64}", t) for t in z["traces"]), "invalid trace hashes")
    p = z["pilot"]
    check(p.shape == ((0,) if initial else (16,)) and p.dtype == np.int32, "wrong pilot")
    check(np.all((p >= 0) & (p <= 96)), "impossible pilot rewards")
    b = 0.5 if initial else int(p.sum()) / 1536
    check(z["baseline"].item() == b, "incorrect baseline")
    e, g, v = z["direct_error"], z["gram"], z["metrics"]
    check(e.shape == (2,) and g.shape == (64, 3, 3) and v.shape == (128, 6), "bad panel size")
    check(all(a.dtype == np.float64 and np.isfinite(a).all() for a in (e, g, v)), "bad floats")
    check(np.all((e >= 0) & (e <= 1e-4)), "failed gradient check")
    check(np.max(np.abs(g - g.swapaxes(1, 2))) < 1e-10, "asymmetric moments")
    check(np.linalg.eigvalsh(g).min() >= -1e-10, "indefinite moments")
    # Reward and product identities use only Bernoulli outcomes and the
    # known pairing permutations. True reciprocal pair successes come in twos.
    wins = v[:, 0] * 96
    check(
        np.all((wins >= 0) & (wins <= 96)) and np.max(np.abs(wins - np.rint(wins))) < 1e-5,
        "impossible success count",
    )
    matched = (v[:, [2, 4]] - b * b) * 96 + 2 * b * wins[:, None]
    count = np.rint(matched).astype(int)
    check(np.max(np.abs(matched - count)) < 1e-4, "impossible joint count")
    total = np.rint(wins).astype(int)[:, None]
    check(np.all((count >= np.maximum(0, 2 * total - 96)) & (count <= total)), "invalid overlap")
    check(not np.any(count[:, 0] % 2), "asymmetric reciprocal overlap")
    check(np.all(v[:, [1, 3, 5]] >= 0), "negative gradient length")
    # The norm of each difference must be feasible for the two logged norms.
    for k in range(3):
        val = g[:, 0, 0] if k == 0 else g[:, 0, 0] - g[:, 0, k] + g[:, k, k] / 4
        u, w = v[:, 1 + 2 * k].reshape(-1, 2).T
        check(
            np.all((u - w) ** 2 <= 2 * val + 1e-7) and np.all((u + w) ** 2 >= 2 * val - 1e-7),
            "inconsistent gradients",
        )
    return z


def compare(original, path):
    with np.load(path, allow_pickle=False) as raw:
        replay = dict(raw)
    check(
        replay["id"].item() == path.stem and replay["ledger"].item() == LEDGER,
        "incorrect replay key",
    )
    check(
        replay["code"].item()
        == sha256(Path(__file__).with_name("replay.py").read_bytes()).hexdigest(),
        "replay program changed",
    )
    for field in ("traces", "pilot", "baseline"):
        check(np.array_equal(original[field], replay[field]), f"replay mismatch {field} {path}")
    errors = replay["errors"]
    check(
        errors.shape == (128, 2) and np.min(errors) >= 0 and np.max(errors) <= 1e-4,
        "unreliable full direct gradients",
    )
    a, b = original["metrics"], replay["metrics"]
    check(b.shape == (128, 8), "replay metrics")
    check(np.array_equal(a[:, ::2], b[:, :6:2]), "different outcomes or partners")
    adjusted = b[:, [1, 6, 7]]
    direct_missing = int(np.count_nonzero((a[:, 1::2] > 1) != (adjusted > 1)))
    check(direct_missing == 0, "clipping indicator changed")
    g, h = original["gram"], replay["gram"]
    check(h.shape == (64, 5, 5), "incomplete direct Gram matrix")
    # The last two gradients were produced by directly differentiating
    # adjusted losses. Compare every inner product, including their cross
    # term, with the value implied by the three original gradient vectors.
    projection = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -0.5, 0], [1, 0, -0.5]])
    expected = projection @ g @ projection.T
    norm = np.sqrt(np.maximum(0, np.diagonal(expected, axis1=1, axis2=2)))
    delta = np.abs(expected - h)
    standardized = delta / np.maximum(1e-12, norm[:, :, None] * norm[:, None, :])
    fresh = np.diagonal(h, axis1=1, axis2=2)[:, 3:]
    computed = g[:, 0, [0]] - g[:, 0, 1:] + np.diagonal(g, axis1=1, axis2=2)[:, 1:] / 4
    result = {
        "direct_error": float(np.max(errors)),
        "logged_norm_error": ratio(b[:, 1:6:2], a[:, 1::2]),
        "direct_norm_error": ratio(adjusted, a[:, 1::2]),
        "gram_standardized_error": float(np.max(standardized)),
        "adjusted_quadratic_error": ratio(fresh, computed),
        "first_error_absolute_gap": float(np.max(np.abs(errors[0] - original["direct_error"]))),
    }
    check(all(value < 1e-4 for value in result.values()), f"replay tolerance {path}: {result}")
    return result, replay["code"].item()


def schedule():
    """Count cyclic shifts that happen to be reciprocal, and repeated tasks."""
    summary = {}
    for horizon in (3, 4):
        rng = np.random.Generator(np.random.PCG64(67002000 + horizon + 934503))
        reciprocal = coincident = same = 0
        for _ in range(128):
            ids = rng.integers(1536, size=48)
            rows = rng.integers(16, size=48, dtype=np.uint32)
            rng.gumbel(size=(horizon, 96, 7))
            shift = int(rng.integers(1, 48))
            reciprocal += int(shift == 24)
            same_task = ids == np.roll(ids, -shift)
            coincidences = same_task & (rows == np.roll(rows, -shift))
            coincident += int(coincidences.sum())
            same += int(same_task.sum())
        summary[horizon] = {
            "shifts": 128,
            "reciprocal": reciprocal,
            "pair_positions": 128 * 48,
            "repeated_task": same,
            "repeated_task_and_row": coincident,
        }
    return summary


def detail(z):
    g = z["gram"].mean(axis=0)
    scores = z["metrics"]
    return {
        "baseline": float(z["baseline"]),
        "mean_return": scores[:, 0].mean(),
        "max_grad_error": z["direct_error"].max(),
        "paired_product": scores[:, 2].mean(),
        "shuffled_product": scores[:, 4].mean(),
        "clip_standard": (scores[:, 1] > 1).mean(),
        "clip_paired": (scores[:, 3] > 1).mean(),
        "clip_shuffled": (scores[:, 5] > 1).mean(),
        "a": g[0, 0],
        "b_pair": g[0, 1],
        "c_pair": g[1, 1],
        "b_shift": g[0, 2],
        "c_shift": g[2, 2],
    }


def crossed(g):
    """Generate 10,000 replicates as literal crossed draws, in memory-bounded chunks."""
    rng = np.random.Generator(np.random.PCG64(67003000))
    seeds = rng.choice(12, size=(10000, 12))
    out = np.empty((10000, 2, 5), dtype=float)
    for i in range(2):
        draws = rng.choice(64, size=(10000, 64))
        relevant = g[:, i, :, :, :][:, :, [0, 0, 1, 0, 2], [0, 1, 1, 2, 2]]
        check(relevant.shape == (12, 64, 5), "crossed moment shape")
        for start in range(0, 10000, 200):
            part = slice(start, start + 200)
            values = relevant[seeds[part, :, None], draws[part, None, :]]
            out[part, i] = values.mean(axis=(1, 2))
    return out


def summaries(g, comparisons, checks=None):
    check(g.shape == (12, 2, 64, 3, 3), "incomplete factorial panel")
    sample = crossed(g)
    if checks is not None:
        from experiments.variance import bootstrap_gram

        weighted = bootstrap_gram(g)[:, :, [0, 0, 1, 0, 2], [0, 1, 1, 2, 2]]
        error = float(np.max(np.abs(sample - weighted)))
        check(error < 1e-10, "different resampled moments")
        checks.update(values=sample.size, max_absolute_error=error)
    for i, label in enumerate(("3", "4", "equal")):
        by_seed = g.mean(axis=(1, 2)) if i == 2 else g[:, i].mean(axis=1)
        target = g.mean(axis=(0, 1, 2)) if i == 2 else g[:, i].mean(axis=(0, 1))
        draws = sample.mean(axis=1) if i == 2 else sample[:, i]
        # A supplemental control comparison uses exactly the same sampled
        # optimizer-seed and draw counts on both sides of the difference.
        gap = (target[1, 1] - target[2, 2]) / 4 + target[0, 2] - target[0, 1]
        resampled = ((draws[:, 2] - draws[:, 4]) / 4 + draws[:, 3] - draws[:, 1]) / draws[:, 0]
        lower, upper = np.percentile(resampled, (2.5, 97.5))
        paired = by_seed[:, 1, 1] / 4 - by_seed[:, 0, 1]
        shifted = by_seed[:, 2, 2] / 4 - by_seed[:, 0, 2]
        comparisons[label] = {
            "estimate": gap / target[0, 0],
            "lo": lower,
            "hi": upper,
            "seed_counts": {
                "seeds": len(by_seed),
                "paired_below_shuffled": int(np.sum(paired < shifted)),
                "paired_below_conventional": int(np.sum(paired < 0)),
                "shuffled_below_conventional": int(np.sum(shifted < 0)),
            },
        }
        for j, name in enumerate(("paired", "shuffled"), 1):
            a, b, c = target[0, 0], target[j, 0], target[j, j]
            check(min(a, c) > 0, "degenerate estimators")
            ratios = (draws[:, 2 * j] / 4 - draws[:, 2 * j - 1]) / draws[:, 0]
            fitted = draws[:, 2 * j - 1] / draws[:, 2 * j]
            lo, hi = np.percentile(ratios, (2.5, 97.5))
            clo, chi = np.percentile(fitted, (2.5, 97.5))
            yield (
                label,
                name,
                {
                    "a": a,
                    "b": b,
                    "c": c,
                    "relative_change": (a + c / 4 - b) / a - 1,
                    "lo": lo,
                    "hi": hi,
                    "coefficient": b / c,
                    "coefficient_lo": clo,
                    "coefficient_hi": chi,
                },
            )


def validate_table(path, expected, columns):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(expected), f"table length {path}")
    seen = set()
    difference = 0.0
    for row in rows:
        sample = tuple(row[k] for k in columns)
        check(sample in expected and sample not in seen, f"invalid result key at {path}")
        fields = expected[sample]
        check(set(row) == set(columns) | set(fields), f"table schema at {path}")
        seen.add(sample)
        for k, value in fields.items():
            observed = float(row[k])
            check(
                abs(observed - value) <= 1e-10 * (1 + abs(value)),
                f"cannot reproduce {k} in {path} for {sample}",
            )
            difference = max(difference, float(abs(observed - value)))
    return difference


def audit(folder, replay=None, seeds=None, *, compare_bootstrap=False):
    partial = seeds is not None
    check(not (partial and compare_bootstrap), "bootstrap checks need the full cohort")
    seeds = SEEDS if seeds is None else tuple(seeds)
    check(seeds and len(seeds) == len(set(seeds)), "wrong seed subset")
    roster = {f"{f}-{s}-{h}.npz" for f in FAMILIES for s in seeds for h in (3, 4)}
    if not partial:
        check(roster == {x.name for x in (folder / "draws").glob("*.npz")}, "draw inventory")
    panels, stats, files, contrasts, verified = {}, {}, {}, {}, {}
    worst = {}
    builds = set()
    for family in FAMILIES:
        factorial = np.empty((len(seeds), 2, 64, 3, 3))
        for index, seed in enumerate(seeds):
            for i, horizon in enumerate((3, 4)):
                name = f"{family}-{seed}-{horizon}.npz"
                source = folder / "draws" / name
                z = read_panel(source, family, seed, horizon)
                panels[family, str(seed), str(horizon)] = detail(z)
                files[name] = sha256(source.read_bytes()).hexdigest()
                factorial[index, i] = z["gram"]
                if replay is not None:
                    gaps, build = compare(z, replay / name)
                    builds.add(build)
                    for k, value in gaps.items():
                        worst[k] = max(worst.get(k, 0.0), value)
        if not partial:
            contrasts[family] = {}
            checks = verified.setdefault(family, {}) if compare_bootstrap else None
            for h, partner, values in summaries(factorial, contrasts[family], checks):
                stats[family, h, partner] = values
    check(len(builds) <= 1, "mixed replay builds")
    tables = {}
    if not partial:
        tables["seeds.csv"] = validate_table(
            folder / "seeds.csv", panels, ("policy", "seed", "horizon")
        )
        tables["variance.csv"] = validate_table(
            folder / "variance.csv", stats, ("policy", "horizon", "partner")
        )
    return {
        "complete": not partial,
        "independent_replay": replay is not None,
        "replay_sha256": next(iter(builds), None),
        "seeds": seeds,
        "panels": len(panels),
        "minibatches": len(panels) * 128,
        "episodes": len(panels) * 128 * 96,
        "calibration_episodes": len(seeds) * 4 * 16 * 96,
        "gradients_replayed": 0 if replay is None else len(panels) * 128 * 5,
        "crossed_replicates": 0 if partial else 10000,
        "raw_bootstrap_comparisons": verified,
        "max_replay_error": worst,
        "max_table_error": tables,
        "cyclic_shift": schedule(),
        "paired_minus_shuffled_over_conventional": contrasts,
        "estimates": {":".join(k): v for k, v in stats.items()},
        "archive": files,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "results/variance")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    p.add_argument("--replay", type=Path, help="local full-gradient replay directory")
    p.add_argument("--compare-bootstrap", action="store_true")
    a = p.parse_args()
    result = audit(a.folder, a.replay, a.seeds, compare_bootstrap=a.compare_bootstrap)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
