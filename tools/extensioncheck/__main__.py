"""Replay the extension protocol in three independent stages."""

import argparse
from pathlib import Path

import numpy as np

from tools.structurecheck import ROOT, digest, equal, fingerprint, require
from tools.unknowncheck.inputs import canonical

from . import freeze, read_json
from .compare import compare
from .decisions import play, summary
from .heads import recover
from .inference import infer
from .systems import inputs, reconstruct


def population(study, out):
    """This stage reads no model weights, traces, or deployment results."""
    version = freeze()
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "systems.json"
    if receipt.exists():
        measured(study, out, read_json(receipt))
        print("Verified existing population receipt", digest(receipt))
        return
    columns, systems = reconstruct(study / "data")
    path = out / "measured.npy"
    if path.exists():
        equal(np.load(path, allow_pickle=False), columns, "prior measurements")
    else:
        with path.open("xb") as fp:
            np.save(fp, columns, allow_pickle=False)
    require(version == freeze(), "source drift during population replay")
    with receipt.open("x") as fp:
        fp.write(canonical({"freeze": version, "systems": systems}) + "\n")
    measured(study, out, read_json(receipt))
    print("Verified every candidate, rejection, optical response and price.", digest(receipt))


def measured(study, out, report):
    require(report["freeze"] == freeze(), "changed replay sources")
    rows, _, records = inputs(study / "data")
    systems = report["systems"]
    require(records == systems["records"], "changed inputs")
    columns = np.load(out / "measured.npy", allow_pickle=False)
    require(fingerprint({"columns": columns}) == systems["measured"], "measurement drift")
    equal(columns, [[r["columns"]["x"], r["columns"][k]] for r in rows for k in "yz"])
    return rows, columns


def store(path, arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as actual:
            require(fingerprint(actual) == fingerprint(arrays), "prior audit differs", path)
    else:
        with path.open("xb") as fp:
            np.savez(fp, **arrays)


def build(study, out):
    """Compute all decisions and effects without opening the experiment's outputs."""
    initial = read_json(out / "systems.json")
    rows, columns = measured(study, out, initial)
    receipt = out / "audit.json"
    require(not receipt.exists(), "audit already complete, use compare", out)
    models, invariance = recover()
    run, signed, masks = play(rows, columns, models)
    store(out / "deployment.npz", run)
    print("Computed", run["specimen"].size, "world trajectories.", flush=True)
    draws, bootstrap = infer(run)
    store(out / "bootstrap.npz", draws)
    report = {
        **initial,
        "invariance": invariance,
        "greedy_masks": masks,
        "deployment": summary(run, signed),
        "bootstrap": bootstrap,
    }
    require(initial["freeze"] == freeze(), "source drift during replay")
    with receipt.open("x") as fp:
        fp.write(canonical(report) + "\n")
    print("Independent audit", digest(receipt))


def verify(study, out, receipt):
    report = read_json(out / "audit.json")
    require(
        read_json(out / "systems.json") == {k: report[k] for k in ("systems", "freeze")},
        "population receipt drift",
    )
    measured(study, out, report)
    if receipt:
        require(report == read_json(receipt), "published audit differs")
    models, diagnostics = recover()
    require(report["invariance"] == diagnostics, "source diagnostic drift")
    with np.load(out / "deployment.npz", allow_pickle=False) as saved:
        equal(saved["roster"], [h.label for h in models], "source roster")
        equal(saved["weights"], [h.weights for h in models], "source weights")
    compare(study, out, report)
    print("All deployments, invariance checks, resamples and six tables matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("population", "build", "compare"))
    parser.add_argument("out", type=Path, help="separate directory for independent results")
    parser.add_argument("--study", type=Path, default=ROOT / "results/extension")
    parser.add_argument(
        "--receipt", type=Path, help="compare against a published independent audit"
    )
    args = parser.parse_args()
    if args.action == "population":
        population(args.study, args.out)
    elif args.action == "build":
        build(args.study, args.out)
    else:
        verify(args.study, args.out, args.receipt)


if __name__ == "__main__":
    main()
