"""Forge internally rehashed copies of the excluded pilot and verify that checks reject them."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tools.bindingfit import digest, require
from tools.bindingfit.literal import objective
from tools.bindingfit.records import load
from tools.bindingfit.tampering import reorder

from .adjoint import network
from .check import verify
from .optimizer import prepare, schedule
from .records import check_design, read_record

CASES = (
    ("next", "dropped_priority_gradient", "manual gradient"),
    ("next", "opposite_fit", "first step"),
    ("max", "reversed_last_gradient", "max-233 training"),
    ("sampled", "different_legal_trajectory", "sampled-233 training"),
    ("partner", "next_float", "partner-233 fit"),
)


def detached(initial, batch, words, trace):
    signals, backward = network(initial, batch, "next")
    loss = objective(words, signals, "joint")
    full, channel = backward(loss.gradient)
    wrong = full.vector(initial) - channel.vector(initial)
    true = trace["gradient_0"]
    fake = wrong * (np.linalg.norm(true)/np.linalg.norm(wrong))
    require(np.max(np.abs(true-fake)) > 2.e-12, "no detectable change")
    trace["gradient_0"] = fake


def damage(folder, scratch):
    check_design(folder, (233,), True)
    require(not scratch.exists(), "choose a fresh output directory")
    require(not scratch.resolve().is_relative_to(folder.resolve()), "separate the output")
    scratch.mkdir(parents=True)
    cache = scratch / "reconstructed"
    verify(folder, pilot=True, cache=cache)
    weights, words, data, _ = prepare()
    stream = schedule(233, weights)
    initial = load(folder / "fit/initial-233.npz")
    details = []
    for method, change, failure in CASES:
        root = scratch / change
        root.mkdir()
        for part in ("fit", "training", "draws", "reports"):
            shutil.copytree(folder / part, root / part)
        shutil.copyfile(folder / "design.json", root / "design.json")
        report_file = root / f"reports/{method}-233.json"
        report = json.loads(report_file.read_bytes())
        trace_file = root / f"training/{method}-233.npz"
        fit_file = root / f"fit/{method}-233.npz"
        trace = load(trace_file)
        info = {"edit": change}
        if change == "dropped_priority_gradient":
            ids = np.repeat(2*stream[0][0], 2)
            ids[1::2] += 1
            detached(initial, data.batch(ids), words[ids], trace)
            np.savez(trace_file, **trace)
        elif change == "opposite_fit":
            shutil.copyfile(root / "training/opposite-233.npz", trace_file)
            shutil.copyfile(root / "fit/opposite-233.npz", fit_file)
            report["mean"] = float(load(trace_file)["reward"].mean())
        elif change == "reversed_last_gradient":
            trace["gradient_7"] = trace["gradient_7"][::-1].copy()
            np.savez(trace_file, **trace)
        elif change == "different_legal_trajectory":
            info.update(reorder(trace, words, stream))
            np.savez(trace_file, **trace)
        elif change == "next_float":
            state = load(fit_file)
            state["cell.bias"][2] = np.nextafter(state["cell.bias"][2], np.inf)
            np.savez(fit_file, **state)
        require(report["trained"] != digest(fit_file) or report["training"] != digest(trace_file),
                "mutation failed")
        report.update(training=digest(trace_file), trained=digest(fit_file))
        report_file.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf8")
        # All of the cheaper structural checks should still accept each copy.
        read_record(root, 233, method, words, stream, initial)
        try:
            verify(root, pilot=True, cache=cache)
        except ValueError as exc:
            require(exc.args[0] == failure, "unexpected rejection", exc)
            field = exc.args[1]
            if failure == "first step":
                field = exc.args[2]
            if failure == "manual gradient":
                field = "gradient_0"
            details.append({**info, "rejected_by": exc.args[0], "field": field})
            continue
        raise ValueError("accepted rehashed alteration", change)
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    report = damage(args.pilot, args.scratch)
    if not args.emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(report == expected, "changed negative control")
    print(json.dumps(report, indent=2, sort_keys=True))
