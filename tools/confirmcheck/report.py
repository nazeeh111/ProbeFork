"""Check weighted population rates and the two fixed confirmation decision rules."""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
from statistics import median

import numpy as np

from tools import check_census as census
from tools import check_contexts as checks
from tools.strictcheck import tables
from tools.strictcheck.population import digest, require

from .streams import MODES, PROTOCOL, SEEDS

DRAWS = 50_000
BOOTSTRAP = 147523
TAIL = Fraction(1, 80)
CONTROLS = ("together", "rotated")


def training(folder, fits):
    table = []
    for run in fits["runs"]:
        stem = f"{run['mode']}-{run['seed']}"
        path = folder / "weights" / (stem + ".jsonl")
        require(digest(path) == run["inputs"][path.name], "training log changed")
        row = checks.decode(path.read_bytes().splitlines()[-1])
        table.append(
            {
                "method": run["mode"],
                "seed": run["seed"],
                "steps": run["steps"],
                "episodes": run["episodes"],
                "padded": 3 * run["episodes"],
                "measured": run["measurements"],
                "solved": run["successes"],
                "exposure": run["exposure"],
                "history": run["trace"],
                "gradient": run["gradient"],
                "weights": run["inputs"][stem + ".safetensors"],
                "cpu": row["cpu"],
                "wall": row["wall"],
            }
        )
    census.check_csv(folder / "tables/training.csv", table)
    return {
        m: {
            k: sum(r[k] for r in table if r["method"] == m)
            for k in ("steps", "episodes", "padded", "measured", "solved")
        }
        for m in MODES
    }


def multiplicities(width):
    """Each row gives the number of occurrences of each whole optimization seed."""
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
    labels = rng.choice(width, size=DRAWS * width).reshape(DRAWS, width)
    slots = np.arange(DRAWS)[:, None] * width + labels
    freq = np.bincount(slots.ravel(), minlength=width * DRAWS).reshape(DRAWS, width)
    require((freq.sum(axis=1) == width).all(), "missing bootstrap seed")
    return freq


def comparisons(scores, seeds=SEEDS):
    """Use exact fractions for differences, counts, signs, quantiles and median."""
    freq = multiplicities(len(seeds))
    rows = []
    for control in CONTROLS:
        diffs, strings = [], []
        for seed in seeds:
            a, b = [
                scores["heldout", method, str(seed)]["success"] for method in ("paired", control)
            ]
            diffs.append(a - b)
            strings.append(str(float(a) - float(b)))
        lo, hi = tables.interval(freq, diffs, TAIL)
        require(lo <= hi, "invalid confidence interval")
        rows.append(
            {
                "rows": "heldout",
                "metric": "success",
                "a": "paired",
                "b": control,
                "level": float(1 - 2 * TAIL),
                "difference": float(sum(diffs) / len(diffs)),
                "lo": float(lo),
                "hi": float(hi),
                "median": float(median(diffs)),
                "positive": sum(d > 0 for d in diffs),
                "equal": diffs.count(0),
                "negative": sum(d < 0 for d in diffs),
                # Archive format stores differences of the binary64 rates.
                "by_seed": " ".join(strings),
            }
        )
    return rows, sha256(freq.astype("<i8", copy=False).tobytes()).hexdigest()


def verdict(effects):
    require(tuple(r["b"] for r in effects) == CONTROLS, "different planned comparisons")
    passes = [r["lo"] > 0 for r in effects]
    return {
        "positive_vs_conventional": passes[0],
        "positive_vs_both_controls": all(passes),
    }


def verify(folder, samples, raw, *, pilot=False):
    dest = folder / "tables"
    seeds = (907,) if pilot else SEEDS
    bounds = tables.information(samples)
    detail, means, scores, costs = tables.estimates(bounds, raw)
    require(
        len(detail) == len(bounds) * (4 + 6 * len(seeds))
        and len(means) == 10 * len(bounds)
        and bounds[0]["ordered_pairs"] == 195072,
        "wrong population or policy roster",
    )
    effects, bootstrap_hash = comparisons(scores, seeds)
    files = {"information": bounds, "per_seed": detail, "policies": means, "contrasts": effects}
    for key, rows in files.items():
        census.check_csv(dest / f"{key}.csv", rows)
    expected = {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "resamples": DRAWS,
        "bootstrap": BOOTSTRAP,
        "decisions": None if pilot else verdict(effects),
    }
    actual = checks.decode((dest / "decision.json").read_bytes())
    require(checks.encode(actual) == checks.encode(expected), "decision differs from the plan")
    return {
        "rows": {key: len(rows) for key, rows in files.items()},
        "heldout_bounds": bounds[0],
        "heldout_policies": [r for r in means if r["rows"] == "heldout"],
        "mean_measurements": costs,
        "exact_heldout": fractions(scores, seeds),
        "bootstrap_frequency_sha256": bootstrap_hash,
        "comparisons": effects,
        "decision": expected,
    }


def historical(folder, source):
    """Check the frozen preflight record against the original two seed-1009 runs.

    These files document the earlier comparison. A new local rerun of the
    historical models can be checked separately with confirmcheck.fit --history.
    """
    preflight = folder / "preflight"
    pins = {name: digest(preflight / name) for name in ("history.json", "pilot.log")}
    require(
        pins
        == {
            "history.json": "332599df2d91ecab9b6ac031169f196efa303a9918867f58c0afcc0cc8e50781",
            "pilot.log": "66b90f3750a1cbd1f9c24ea3b86833c3d470612b9c6915da54ff58017a274275",
        },
        "modified preflight record",
    )
    item = checks.decode((preflight / "history.json").read_bytes())
    lines = (preflight / "pilot.log").read_text().splitlines()
    require(
        item["protocol"] == PROTOCOL
        and item["excluded_seed"] == 1009
        and set(item["outcomes"]) == {"together", "paired"},
        "unexpected preflight cases",
    )
    for mode, record in item["outcomes"].items():
        stem = source / "weights" / f"{mode}-1009"
        final = checks.decode(stem.with_suffix(".jsonl").read_bytes().splitlines()[-1])
        copy = record["replication"]
        require(
            final == record["source"]
            and final["step"] == 384
            and final["archive"] == digest(stem.with_suffix(".npz"))
            and final["weights"] == digest(stem.with_suffix(".safetensors"))
            and final.keys() == copy.keys()
            and all(copy[k] == final[k] for k in final.keys() - {"cpu", "wall", "weights"})
            and record["check"] in lines,
            "record of earlier fit disagrees with original",
        )
    return pins


def fractions(scores, seeds):
    """Retain the exact primary endpoint and paired differences for independent reuse."""
    endpoint = {
        method: [scores["heldout", method, str(s)]["success"] for s in seeds] for method in MODES
    }
    paired = {}
    for control in CONTROLS:
        diff = [x - y for x, y in zip(endpoint["paired"], endpoint[control], strict=True)]
        paired[control] = {
            "mean": str(sum(diff) / len(diff)),
            "median": str(median(diff)),
            "differences": [str(x) for x in diff],
        }
    return {
        "means": {k: str(sum(v) / len(v)) for k, v in endpoint.items()},
        "paired_minus": paired,
    }
