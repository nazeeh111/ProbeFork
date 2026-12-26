"""Generate estimates independently, then verify the experiment's raw archives."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.unknowncheck.inputs import canonical, unique

from . import COPIES, HERE, ROOT, digest, equal, fingerprint, logical, pin, require
from .decisions import fixed_scores, load_models, rollout, summarize
from .inference import decisions, inference
from .systems import read, reconstruct


def frozen():
    pin()
    sources = json.loads((HERE / "frozen.json").read_bytes(), object_pairs_hook=unique)
    for path, expected in sources.items():
        require(digest(ROOT / path) == expected, "changed replay source", path)
    return logical(sources)


def model_inputs(models):
    return fingerprint(
        {
            "labels": np.array([p.label for p in models]),
            "weights": np.array([p.weights for p in models]),
        }
    )


def population(study, temperature, out):
    """Verify selection and physical measurements without loading any policies."""
    freeze = frozen()
    out.mkdir(parents=True, exist_ok=False)
    columns, devices = reconstruct(study / "data", temperature)
    np.save(out / "measured.npy", columns, allow_pickle=False)
    require(frozen() == freeze, "sources changed during selection")
    devices["measured"] = fingerprint({"columns": columns})
    (out / "systems.json").write_text(canonical({"freeze": freeze, "systems": devices}) + "\n")
    print("Verified all training and evaluation devices and controls.", flush=True)


def verify_inputs(study, out, record):
    require(record["freeze"] == frozen(), "replay version")
    devices = record["systems"]

    def unchanged(name):
        rows = read(study / "data" / (name + ".jsonl.gz"))
        require(logical(rows) == devices[name], "changed source records", name)
        return rows

    unchanged("train")
    unchanged("ledger")
    with np.load(study / "data/inputs.npz", allow_pickle=False) as controls:
        require(fingerprint(controls) == devices["controls"], "changed inputs")
    columns = np.load(out / "measured.npy", allow_pickle=False)
    require(fingerprint({"columns": columns}) == devices["measured"], "measured input drift")
    return unchanged("aperture"), columns


def build(study, out):
    initial = json.loads((out / "systems.json").read_bytes(), object_pairs_hook=unique)
    rows, columns = verify_inputs(study, out, initial)
    models = load_models(study / "fit")
    require(not (out / "audit.json").exists(), "already scored")
    runs, signs, maxima = rollout(rows, columns, models)
    for d, run in zip(COPIES, runs, strict=True):
        np.savez(out / f"{d}.npz", **run)
    print("Computed both deployments from measured responses and weights.", flush=True)
    bootstrap, estimates = inference(runs)
    np.savez(out / "bootstrap.npz", **bootstrap)
    record = {
        **initial,
        "models": model_inputs(models),
        "fixed_logits": fixed_scores(),
        "greedy_masks": maxima,
        "deployment": summarize(runs, signs),
        "bootstrap": estimates,
    }
    require(frozen() == initial["freeze"], "sources changed during replay")
    (out / "audit.json").write_text(canonical(record) + "\n")
    print("Independent receipt", digest(out / "audit.json"))


def verify_array(key, actual, expected):
    if key in {"seeds", "pairs", "effects", "draws", "endpoints"}:
        require(actual.dtype == expected.dtype, "bootstrap dtype", key)
    elif expected.dtype.kind in "iu":
        require(actual.dtype.kind in "iu", "noninteger field", key)
    else:
        require(actual.dtype.kind == expected.dtype.kind, "unexpected dtype", key)
    if key == "endpoints":
        require(actual.shape == expected.shape, "interval dimensions")
        require(np.allclose(actual, expected, rtol=0, atol=2e-15), "interval discrepancy")
        for method, contrast in np.ndindex(expected.shape[1:]):
            observed = decisions(*actual[:, method, contrast], contrast == 3)
            intended = decisions(*expected[:, method, contrast], contrast == 3)
            require(observed == intended, "decision discrepancy", method, contrast)
    else:
        equal(actual, expected, key)


def compare_archive(claim, independent, manifest):
    with (
        np.load(claim, allow_pickle=False) as actual,
        np.load(independent, allow_pickle=False) as expected,
    ):
        require(
            sorted(actual.files) == sorted(expected.files) == sorted(manifest),
            "archive fields",
            claim,
        )
        for key in sorted(manifest):
            trial = expected[key]
            require(fingerprint({key: trial})[key] == manifest[key], "altered replay", key)
            verify_array(key, actual[key], trial)


def compare(study, out, bootstrap, receipt=None):
    record = json.loads((out / "audit.json").read_bytes(), object_pairs_hook=unique)
    if receipt is not None:
        require(
            record == json.loads(receipt.read_bytes(), object_pairs_hook=unique),
            "independent receipt drift",
        )
    verify_inputs(study, out, record)
    require(record["models"] == model_inputs(load_models(study / "fit")), "changed coefficients")
    for d in COPIES:
        compare_archive(
            study / f"deployment/{d}.npz", out / f"{d}.npz", record["deployment"][str(d)]["arrays"]
        )
    compare_archive(bootstrap, out / "bootstrap.npz", record["bootstrap"]["arrays"])
    print("All prices, deployments and paired inference arrays matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("population", "build", "compare"))
    parser.add_argument("out", type=Path, help="independent replay directory")
    parser.add_argument("--study", type=Path, default=ROOT / "results/structure")
    parser.add_argument("--temperature", type=Path, default=ROOT / "results/temperature")
    parser.add_argument("--bootstrap", type=Path, help="experiment bootstrap archive")
    parser.add_argument("--receipt", type=Path, help="published replay receipt to compare")
    args = parser.parse_args()
    if args.action == "population":
        population(args.study, args.temperature, args.out)
    elif args.action == "build":
        build(args.study, args.out)
    else:
        compare(args.study, args.out, args.bootstrap or args.study / "bootstrap.npz", args.receipt)


if __name__ == "__main__":
    main()
