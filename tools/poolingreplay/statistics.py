"""Bootstrap the finite seed panel and the separate samples of physical systems."""

from fractions import Fraction as Q
from hashlib import sha256
from math import factorial, lcm

import numpy as np

from tools.bindingreplay.metrics import percentile

from . import MODES, SEEDS, VARY, native, require
from .rates import combine

PRIMARY = (
    ("next", "shared"),
    ("next", "mean"),
    ("next", "eligible"),
    ("next", "opposite"),
    ("max", "shared"),
    ("max", "mean"),
)
SECONDARY = (
    *((x, "rollout") for x in MODES),
    *((x, "initial-" + native(x)) for x in MODES),
    ("partner", "sampled"),
)
CROSSED = (("next", "mean"), ("max", "mean"), ("next", "rollout"), ("max", "rollout"))


def draws(seed, shapes):
    """Recover the exact integer stream from raw PCG64 words and check the API call.

    To sample k equiprobable categories use the high half of a 32x32
    product and reject the short interval at the low end of the low half.
    Maintain stream position across stratum boundaries.
    """
    need = sum(n * k for n, k in shapes)
    raw = np.random.PCG64(seed).random_raw((need + 1) // 2 + 32)
    source = np.column_stack((raw & 0xFFFFFFFF, raw >> 32)).ravel()
    verify = np.random.default_rng(seed)
    start = 0
    for n, k in shapes:
        y = source[start : start + n * k + 48] * k
        cutoff = (1 << 32) % k
        valid = np.flatnonzero((y & 0xFFFFFFFF) >= cutoff)[: n * k]
        require(len(valid) == n * k, "insufficient random words")
        start += int(valid[-1]) + 1
        rows = (y[valid] >> 32).astype(np.uint8).reshape(n, k)
        require(np.array_equal(rows, verify.integers(0, k, size=(n, k))), "wrong resampling stream")
        yield rows


def code(name, seed):
    if name.startswith("initial-"):
        return f"initial:{seed}:{name[8:]}"
    if name in MODES:
        return f"{name}:{seed}:{native(name)}"
    return name


def differences(values, left, right):
    return [values[code(left, s)]["success"] - values[code(right, s)]["success"] for s in SEEDS]


def confidence(totals, base, tail):
    ordered = np.sort(totals)
    low = percentile(ordered, base, tail)
    high = percentile(ordered, base, 1 - tail)
    return {"lo": str(low), "hi": str(high), "level": str(1 - 2 * tail)}


def effect(delta, indices, primary):
    """Use integer sums until taking the interpolated order statistics."""
    base = lcm(*(q.denominator for q in delta))
    scaled = [int(q * base) for q in delta]
    require(max(map(abs, scaled)) * len(SEEDS) < 2**63, "seed scores overflow")
    totals = np.array(scaled, np.int64)[indices].sum(axis=1)
    limits = confidence(totals, len(SEEDS) * base, Q(1, 240) if primary else Q(1, 40))
    return dict(
        primary=primary,
        mean=str(sum(delta) / len(delta)),
        by_seed=list(map(str, delta)),
        positive=sum(v > 0 for v in delta),
        negative=sum(v < 0 for v in delta),
        tied=delta.count(0),
        passed=bool(Q(limits["lo"]) > 0) if primary else None,
        **limits,
    )


def main_contrasts(groups):
    (indices,) = draws(240143, [(60000, 24)])
    rows = []
    for group in sorted(groups):
        comparisons = SECONDARY + (PRIMARY if group == "paired" else ())
        for a, b in comparisons:
            diff = differences(groups[group][1], a, b)
            row = effect(diff, indices, group == "paired" and (a, b) in PRIMARY)
            rows.append(dict(population=group, a=a, b=b, **row))
    return sha256(indices).hexdigest(), rows


def model_grid(parts, kind):
    """Place every panel at its original index before subsetting by mechanism."""
    chunks = [part for part in parts if part["key"].startswith(kind + "-")]
    ids = np.concatenate([p["ids"] for p in chunks])
    require(np.array_equal(np.sort(ids), np.arange(128)), "single population IDs", kind)
    labels = np.concatenate([p["strata"] for p in chunks])[np.argsort(ids)]
    require(labels.tolist() == ["mechanism", "structure"] * 64, "panel strata", kind)
    system = {}
    for label in ("next", "mean", "max", "rollout"):
        mat = np.zeros((24, 128), np.int64)
        for piece in chunks:
            choices = piece["names"].tolist()
            index = [choices.index(code(label, s)) for s in SEEDS]
            mat[:, piece["ids"]] = piece["totals"][index, :, 0]
        system[label] = mat
    return system


def crossed(parts, groups):
    """Apply each bootstrap system index to the same bootstrap draw of seeds."""
    opt, *systems = draws(240144, [(20000, 24)] + [(20000, 64)] * 4)
    checks = [sha256(x).hexdigest() for x in (opt, *systems)]
    per_seed = np.zeros((len(opt), 24), np.int32)
    np.add.at(per_seed, (np.arange(len(opt))[:, None], opt), 1)
    require(np.all(per_seed.sum(axis=1) == 24), "resampled seed counts")
    results = {}
    for i, domain in enumerate(VARY):
        values = model_grid(parts, domain)
        for a, b in CROSSED:
            diff = values[a] - values[b]
            combined = np.zeros(20000, np.int64)
            for h in (0, 1):
                # Seed multiplicities on one axis. On the other use the literal
                # sampled systems, preserving duplicates without forming weights.
                measurements = diff[:, h::2]
                totals = np.einsum("rs,si->ri", per_seed, measurements, dtype=np.int64)
                picked = np.take_along_axis(totals, systems[2 * i + h], axis=1)
                combined += picked.sum(axis=1)
                for k in (0, 717, 19999):
                    direct = measurements[np.ix_(opt[k], systems[2 * i + h][k])]
                    require(direct.sum() == picked[k].sum(), "crossed draw discrepancy")
            results[domain, a, b] = (combined, int(diff.sum()))
    output = []
    for tag in ("single", *VARY):
        kinds = VARY if tag == "single" else (tag,)
        denominator = len(kinds) * 128 * 24 * 16 * factorial(7)
        for a, b in CROSSED:
            selection = [results[k, a, b] for k in kinds]
            actual = Q(sum(n for _, n in selection), denominator)
            require(
                actual == sum(differences(groups[tag][1], a, b)) / 24, "crossed central mean", tag
            )
            limits = confidence(sum(arr for arr, _ in selection), denominator, Q(1, 40))
            output.append(dict(population=tag, a=a, b=b, mean=str(actual), **limits))
    return checks, output


def panel(parts):
    groups = combine(parts)
    matrix, contrasts = main_contrasts(groups)
    crossed_draws, joint = crossed(parts, groups)
    return groups, contrasts, joint, {"seed_matrix": matrix, "crossed_draws": crossed_draws}


def summary(groups, effects, joint, randomness):
    def one(mode):
        return {
            field: str(sum(groups["paired"][1][code(mode, s)][field] for s in SEEDS) / 24)
            for field in ("success", "opening", "purchases", "optimal", "switch", "both", "slot")
        }

    labels = (
        *MODES,
        "initial-next",
        "initial-max",
        "shared",
        "analytic",
        "rollout",
        "changed",
        "other",
    )
    return {
        "inputs": randomness,
        "population_sizes": {k: n for k, (n, _) in groups.items()},
        "paired": {mode: one(mode) for mode in labels},
        "primary": [x for x in effects if x["primary"]],
        "crossed": joint,
        "secondary_count": sum(not x["primary"] for x in effects),
    }


def report(parts):
    return summary(*panel(parts))
