"""Exercise the verification boundaries on rehashed copies of the excluded pilot."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from . import DATA, digest, require
from .actor import initialize
from .check import verify
from .circuits import check
from .optimizer import arrays, prepare
from .records import check_record, load, read, roster, sampled
from .streams import schedule

CASES = (
    ("informed", "wrong_setting", "wrong terminal reward"),
    ("own", "premature_proof", "wrong stop"),
    ("partner", "wrong_mate", "credit assignment"),
    ("specimen", "joint_score", "first objective"),
    ("masked", "unmasked_input", "first objective"),
    ("own", "reordered_purchases", "own-257 training"),
    ("assisted", "reversed_gradient", "assisted-257 training"),
    ("partner", "adjacent_weight", "partner-257 fit"),
)


def locate(words, stream, actions, kind):
    """Find a purchase after proof or a state with different per-setting verdicts."""
    for i, step in enumerate(actions):
        for k, history in enumerate(step):
            table = words[stream[0][i, k//2]].tolist()
            label = int(stream[1][i, k//2])
            truth = table[(k % 2)*16+label]
            live = list(range(32))
            for d, j in enumerate(history):
                if j < 0:
                    break
                if kind == "premature_proof" and all(w % 16 == label for w in live):
                    require(len({table[w] for w in live}) > 1, "no follow-up purchase")
                    return i, k, {"at_depth": d, "specimen": label}
                live = [w for w in live if ((table[w] ^ truth) >> int(j)) & 1 == 0]
            counts = [sum(w//16 == side for w in live) for side in range(2)]
            if kind == "wrong_setting" and min(counts) == 1 and max(counts) > 1:
                return i, k, {"survivors": counts, "actual_setting": k % 2}
    raise ValueError("no witness", kind)


def reorder(trace, words, stream):
    """Change two decisions while preserving the tested set, legality, stop and rewards."""
    tests = trace["actions"]
    for i in range(1, len(tests)-1):
        for k, row in enumerate(tests[i]):
            if row[2] < 0:
                continue
            original = row.copy()
            row[1:] = original[2:0:-1]
            try:
                sampled("own", words, stream, trace)
            except ValueError:
                row[:] = original
                continue
            return {"step": i, "trajectory": k, "old": original.tolist(), "new": row.tolist()}
    raise ValueError("no legal purchase reordering")


def alter(root, method, kind, words, stream):
    key = f"{method}-257"
    trace_file = root / f"training/{key}.npz"
    fit_file = root / f"fit/{key}.npz"
    report_file = root / f"reports/{key}.json"
    record = read(report_file)
    trace = load(trace_file)
    details = {}
    if kind in ("joint_score", "unmasked_input"):
        other = "joint" if kind == "joint_score" else "specimen"
        shutil.copyfile(root / f"training/{other}-257.npz", trace_file)
        shutil.copyfile(root / f"fit/{other}-257.npz", fit_file)
    elif kind == "adjacent_weight":
        fit = load(fit_file)
        fit["0.0.weight"][0, 0] = np.nextafter(fit["0.0.weight"][0, 0], np.inf)
        np.savez(fit_file, **fit)
    else:
        if kind in ("wrong_setting", "premature_proof"):
            i, k, witness = locate(words, stream, trace["actions"], kind)
            details = {"step": i, "trajectory": k, **witness}
            if kind == "wrong_setting":
                trace["rewards"][i, k] = 1-trace["rewards"][i, k]
                center = 0.5
                for t, pay in enumerate(trace["rewards"]):
                    trace["baseline"][t] = center
                    trace["multiplier"][t] = pay-center
                    center = center*0.95 + pay.mean()*0.05
            else:
                trace["actions"][i, k, witness["at_depth"]:] = -1
                record["purchases"] = int((trace["actions"] >= 0).sum())
        elif kind == "wrong_mate":
            own = trace["rewards"] - trace["baseline"][:, None]
            trace["multiplier"] = own - 0.5*np.roll(own, 2, axis=1)
        elif kind == "reordered_purchases":
            details = reorder(trace, words, stream)
        elif kind == "reversed_gradient":
            trace["last"] = trace["last"][::-1].copy()
        else:
            raise ValueError(kind)
        np.savez(trace_file, **trace)
    require(digest(trace_file) != record["training"] or digest(fit_file) != record["fit"],
            "alteration failed")
    record.update(fit=digest(fit_file), training=digest(trace_file))
    report_file.write_text(json.dumps(record, sort_keys=True, indent=2)+"\n", encoding="utf8")
    return details


def exercise(pilot, scratch):
    roster(pilot, (257,))
    require(not scratch.exists(), "choose a new output directory")
    require(not scratch.resolve().is_relative_to(pilot.resolve()), "separate the output")
    scratch.mkdir(parents=True)
    cache = scratch / "refits"
    verify(pilot, pilot=True, cache=cache)
    _, table, _ = prepare(True)
    stream = schedule(257)
    init = arrays(initialize(257))
    findings = []
    for method, kind, expected in CASES:
        root = scratch / kind
        root.mkdir()
        for sub in ("training", "fit", "draws", "reports"):
            shutil.copytree(pilot / sub, root / sub)
        details = alter(root, method, kind, table.words, stream)
        if expected in ("wrong terminal reward", "wrong stop", "credit assignment"):
            layer = "trajectory"
        else:
            check_record(root, 257, method, table.words, stream, init)
            layer = "first update" if expected == "first objective" else "refit"
        try:
            verify(root, pilot=True, cache=cache)
        except ValueError as problem:
            require(problem.args[0] == expected, "unexpected failure", problem)
            findings.append({"edit": kind, "method": method, "test": layer,
                             "failure": list(problem.args), **details})
            continue
        raise ValueError("accepted changed archive", kind)
    with gzip.open(DATA) as f:
        first = json.loads(next(f))
    first["columns"]["left"][0] ^= 1
    try:
        check(first)
    except ValueError as problem:
        require(problem.args == ("training prediction", "left"), "wrong circuit check")
        findings.append({"edit": "one_wrong_prediction", "test": "circuit"})
        return findings
    raise ValueError("accepted a changed response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    output = exercise(args.pilot, args.scratch)
    if not args.emit:
        require(read(Path(__file__).with_suffix(".json")) == output, "changed tampering results")
    print(json.dumps(output, indent=2, sort_keys=True))
