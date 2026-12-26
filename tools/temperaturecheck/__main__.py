"""Replay from the protocol, original reader metadata, raw tables, logits and indices."""

import argparse
import hashlib
import io
import json
import os
import platform
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

from .crossed import AXES, CONTRASTS, crossed, effects, intervals, weights
from .records import BASE, ROOT, Inputs, check
from .scores import DOMAINS, evaluate, fit_table, point_fits


def primary(rows, seeds):
    table = {(r["policy"], r["scale"], r["seed"]): r["brier"] for r in rows}

    def values(policy, scale):
        return np.array([table[policy, scale, s] for s in seeds])

    return effects(
        values("smol", "unit"),
        values("smol", "fit_circuit/smol"),
        values("smol", "fit_circuit/random"),
        values("smol", "fit_optics/random"),
        values("random", "fit_circuit/smol"),
        values("random", "fit_circuit/random"),
    )


def replay(inputs):
    tables = np.stack([fit_table(inputs.archive(key)) for key in DOMAINS])
    winners, scales, fitted = point_fits(tables, inputs.seeds, inputs.original)
    rows = []
    for key in inputs.cohorts:
        if key in DOMAINS:
            continue
        reports = inputs.archive(key)
        cohort = list(evaluate(key, reports, inputs.seeds, scales))
        rows.extend(cohort)
        if key == "optics":
            sizes = [len(inputs.seeds)] + [inputs.cohorts[k]["count"] for k in AXES[1:]]
            with np.load(io.BytesIO(inputs.read(f"{BASE}/bootstrap.npz")), allow_pickle=False) as z:
                point, draws, frozen, choices, diagnostics = crossed(
                    reports, tables, winners, weights(z, sizes)
                )
            check(np.abs(point - primary(cohort, inputs.seeds)) < 2e-13, "primary inconsistency")
            fixed = {
                r["scale"]: r["brier"]
                for r in cohort
                if r["policy"] == "smol" and r["seed"] is None
            }
        del reports
    samples = io.BytesIO()
    np.savez_compressed(samples, refitted=draws, conditional=frozen, choices=choices)
    files = {
        "metrics.jsonl": b"".join(
            json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n" for row in rows
        ),
        "samples.npz": samples.getvalue(),
    }
    record = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "inputs": inputs.digests,
        "seeds": inputs.seeds,
        "fits": fitted,
        "contrasts": CONTRASTS,
        "per_seed": point.tolist(),
        "mean": point.mean(axis=0).tolist(),
        "intervals": intervals(draws),
        "conditional_on_point_fits": intervals(frozen),
        "fit_diagnostics": diagnostics,
        "draws": len(draws),
        "metric_rows": len(rows),
        "fixed_minus_matched": fixed["fixed"] - fixed["fit_circuit/smol"],
        "code": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob("*.py")
        },
        "outputs": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["replay.json"] = (
        json.dumps(record, allow_nan=False, sort_keys=True, indent=2).encode() + b"\n"
    )
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work/scale-ref26/replay")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("select a new output directory")
    output = replay(Inputs())
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, data in output.items():
        target = args.out / filename
        with target.open("xb") as stream:
            stream.write(data)
        check(target.read_bytes() == data, "write verification failed: " + filename)
