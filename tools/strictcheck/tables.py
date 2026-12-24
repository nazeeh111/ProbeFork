"""Rebuild the strict tables from response words, actions and exact counts.

Every weight belongs to an ordered pair. Average within a size before
combining sizes. Keep rational rates through the seed bootstrap, independent
of the producer's floating-point reductions and percentile implementation.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import isfinite, lcm

import numpy as np

from tools import check_census as census
from tools import check_contexts as checks

from . import population, records
from .population import MODES, SEEDS, digest, require

HELD = (12, 14, 18, 20)
SCOPES = {"heldout": HELD, **{str(n): (n,) for n in (*HELD, 16)}}
PRIMARY = (("together", "replaced"), ("together", "apart"), ("paired", "together"))
OTHER = (
    ("paired", "restricted"),
    ("paired", "replaced"),
    ("paired", "initial"),
    ("together", "initial"),
    ("step_together", "together"),
    ("step_paired", "paired"),
    ("step_paired", "step_together"),
    ("step_paired", "step_last"),
)
DRAWS = 20_000
METRICS = ("success", "opening", "both", "switch")


def check_population(path, audit):
    expected = {}
    for name in ("strict", "replaced"):
        group = expected[name] = {}
        for which, field in (("representatives", "records"), ("weighted", "weighted")):
            counts = audit[which][name + "_16"]
            group[field] = {
                key: counts[key] for key in ("total", "labeled_pairs", "all_profiles", "disjoint")
            }
            group[field].update(
                original_set=counts.get("both_original", counts["total"]),
                all_three=counts["matched_and_disjoint"],
            )
    require(checks.decode(path.read_bytes()) == expected, "wrong control population table")


def multiset(draws):
    """Scatter whole episodes into their original IDs, keeping the order within each one."""
    ids, panels, rows, noise = draws
    key = sha256()
    for field in (panels, rows, noise.swapaxes(1, 2)):
        y = field.reshape(ids.size, -1)
        ordered = np.empty_like(y, order="C")
        ordered[ids.ravel()] = y
        key.update(ordered.tobytes())
    return key.hexdigest()


def training(folder, fit):
    """Reconstruct logged counts and check the source of every derived training field."""
    roster = [(s, m) for s in SEEDS for m in MODES]
    require(
        fit["complete"] and [(r["seed"], r["mode"]) for r in fit["runs"]] == roster,
        "incomplete optimization replay",
    )
    data, words = population.training_population(folder)
    bank = records.bank()
    jobs = iter(fit["runs"])
    table = []
    for seed in SEEDS:
        schedule = records.schedule(folder, data["weights"], seed, 384)
        draws_path = folder / "draws" / f"{seed}.npz"
        first, bags = {}, {}
        for mode in MODES:
            obs, logs, _, pins = records.read(folder, seed, mode, 384, data, bank)
            pins[draws_path.name] = digest(draws_path)
            draws, states = records.stream(data, words, schedule, mode)
            result = records.evidence(mode, draws, states, obs, logs)
            require(
                next(jobs) == dict(seed=seed, mode=mode, inputs=pins, **result),
                f"fit evidence differs for {mode}-{seed}",
            )
            bags[mode] = multiset(draws)
            first[mode] = obs["tests"][0].copy()
            for name in ("cpu", "wall"):
                times = [0, *(row[name] for row in logs.values())]
                require(
                    all(isfinite(b) and b >= a for a, b in itertools.pairwise(times)),
                    f"invalid {name} readings",
                )
            table.append(
                {
                    "method": mode,
                    "seed": seed,
                    "steps": result["steps"],
                    "episodes": result["episodes"],
                    "padded": obs["tests"].size,
                    "measured": result["measurements"],
                    "solved": result["successes"],
                    "exposure": result["exposure"],
                    "multiset": bags[mode],
                    "history": result["trace"],
                    "gradient": result["gradient"],
                    "weights": pins[f"{mode}-{seed}.safetensors"],
                    "cpu": logs[384]["cpu"],
                    "wall": logs[384]["wall"],
                }
            )
        require(np.array_equal(first["paired"], first["together"]), "unequal first batch")
        require(
            len({bags[m] for m in MODES if m != "replaced"}) == 1
            and bags["replaced"] != bags["together"],
            "exogenous exposure mismatch",
        )
    census.check_csv(folder / "tables/training.csv", table)
    return {
        mode: {
            k: sum(r[k] for r in table if r["method"] == mode)
            for k in ("episodes", "padded", "measured", "solved")
        }
        for mode in MODES
    }


def information(samples):
    """Compute common-opening and full observation limits from complete words."""
    return [
        dict(rows=scope, **census.opening_bounds([r for r in samples if r[0] in sizes]))
        for scope, sizes in SCOPES.items()
    ]


def estimates(bounds, raw):
    """Normalize each pair's two arms, rows and common priorities exactly once."""
    detail, means, scores, tests = [], [], {}, {}
    for info in bounds:
        scope, mass = info["rows"], info["ordered_pairs"]
        sizes = SCOPES[scope]
        require(mass == sum(census.SIZES[n] for n in sizes), "wrong population mass")
        shared = Fraction(info["shared_fraction"])
        groups = defaultdict(list)
        for label in raw[sizes[0]]:
            method, _, seed = label.partition(":")
            values = {
                metric: sum(raw[n][label][metric] for n in sizes) / mass
                for metric in (*METRICS, "tests")
            }
            opening, success = values["opening"], values["success"]
            require(
                0 <= success <= opening <= Fraction(info["oracle_fraction"])
                and 0 <= values["both"] <= values["switch"] <= 1
                and 1 <= values["tests"] <= 3,
                f"inconsistent rates for {scope}, {label}",
            )
            if not method.startswith("step_"):
                limited = method in ("entropy", "last", "restricted")
                ceiling = info["restricted_fraction" if limited else "full_fraction"]
                require(opening <= Fraction(ceiling), "opening exceeds information bound")
                if limited:
                    require(values["switch"] == 0, "restricted observations distinguished arms")
            values.update(margin=opening - shared, realized=success - shared)
            groups[method].append(values)
            scores[scope, method, seed] = values
            detail.append(
                dict(
                    rows=scope,
                    policy=method,
                    seed=seed,
                    **{k: float(v) for k, v in values.items() if k != "tests"},
                    opening_fraction=str(opening),
                    success_fraction=str(success),
                )
            )
        tests[scope] = {}
        for method, rows in groups.items():
            avg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            tests[scope][method] = str(avg.pop("tests"))
            means.append(
                dict(
                    rows=scope,
                    policy=method,
                    runs=len(rows),
                    **{k: float(v) for k, v in avg.items()},
                )
            )
    return detail, means, scores, tests


def resamples():
    """A row counts appearances of each optimization seed in a paired resample."""
    rng = np.random.Generator(np.random.PCG64(88973))
    width = len(SEEDS)
    draws = rng.choice(width, size=DRAWS * width)
    bins = draws.reshape(-1, width) + width * np.arange(DRAWS)[:, None]
    freq = np.bincount(bins.ravel(), minlength=DRAWS * width).reshape(-1, width)
    require(np.all(freq.sum(1) == width), "incomplete bootstrap draws")
    return freq


def interval(freq, differences, tail):
    """Interpolate between adjacent order statistics of exact bootstrap means."""
    scale = lcm(*(d.denominator for d in differences))
    numerators = [int(d * scale) for d in differences]
    count = len(numerators)
    require(max(map(abs, numerators)) * count < 2**63, "integer overflow in resampling")
    ordered = np.sort(freq @ np.asarray(numerators, dtype=np.int64))

    def endpoint(q):
        lower = (len(ordered) - 1) * q
        i = int(lower)
        a, b = int(ordered[i]), int(ordered[i + 1])
        return (a + (lower - i) * (b - a)) / (count * scale)

    return endpoint(tail), endpoint(1 - tail)


def contrasts(scores):
    """Check the three planned comparisons and every pointwise secondary interval."""
    freq = resamples()
    for size in ("heldout", "16", *map(str, HELD)):
        for metric in METRICS:
            for left, right in PRIMARY + OTHER:
                primary = size == "heldout" and metric == "success" and (left, right) in PRIMARY
                tail = Fraction(1, 120 if primary else 40)
                a = [scores[size, left, str(s)][metric] for s in SEEDS]
                b = [
                    scores[size, right, "" if right == "step_last" else str(s)][metric]
                    for s in SEEDS
                ]
                diffs = [u - v for u, v in zip(a, b, strict=True)]
                lo, hi = interval(freq, diffs, tail)
                # Only this serialized field is defined by differences of printed
                # binary64 rates. Tests, arithmetic and ranks use the rationals.
                text = " ".join(str(float(u) - float(v)) for u, v in zip(a, b, strict=True))
                yield {
                    "rows": size,
                    "metric": metric,
                    "a": left,
                    "b": right,
                    "primary": int(primary),
                    "level": float(1 - 2 * tail),
                    "difference": float(sum(diffs) / len(diffs)),
                    "lo": float(lo),
                    "hi": float(hi),
                    "positive": sum(d > 0 for d in diffs),
                    "equal": diffs.count(0),
                    "by_seed": text,
                }


def verify(folder, samples, raw):
    dest = folder / "tables"
    bounds = information(samples)
    detail, means, scores, tests = estimates(bounds, raw)
    effects = list(contrasts(scores))
    groups = {"information": bounds, "per_seed": detail, "policies": means, "contrasts": effects}
    for key, rows in groups.items():
        census.check_csv(dest / f"{key}.csv", rows)
    planned = [r for r in effects if r["primary"]]
    require(len(planned) == 3 and len(effects) == 264, "missing comparisons")
    return {
        "rows": {k: len(v) for k, v in groups.items()},
        "heldout_bounds": bounds[0],
        "heldout_policies": [r for r in means if r["rows"] == "heldout"],
        "mean_measurements": tests,
        "paired_seed_draws": DRAWS,
        "planned": planned,
    }
