"""Optional integration test with the actual C++ kernels and masked model calls.

Build the kernels with python -m experiments.native first. The portable
verification in replay.py does not require this module.
"""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load

from experiments import native
from experiments.smol import Bank, SmolPolicy
from experiments.train import GridPolicy
from tools.check_census import RESULTS

from .bounds import EVIDENCE
from .model import ensure


def model(name, ledger):
    method, seed = name.split(":")
    key = f"weights/{method}-{seed}.safetensors"
    data = (RESULTS / key).read_bytes()
    ensure(hashlib.sha256(data).hexdigest() == ledger[key], "unverified weights")
    state = load(data)
    if method == "grid":
        actor = GridPolicy()
    else:
        actor = SmolPolicy(34, Bank(*(state[k] for k in Bank._fields)))
    actor.load_state_dict(state)
    return actor.eval()


def count(n, columns, budget, decisions, forced):
    """Play all hidden rows. An optional prefix visits tests 0 through B-2."""
    total = 0
    for i in range(n):
        s = (1 << n) - 1
        for h in range(budget, 0, -1):
            if (s, h) not in decisions:
                break
            j = budget - h if forced and h > 1 else decisions[s, h]
            c = columns[j]
            s &= c if c & (1 << i) else ~c
        total += int(not any(0 < (s & c) < s for c in columns))
    return total


def run(n, columns, budget, stem, names, ledger):
    """Visit every reachable splitting state, grouping only by horizon."""
    states = {(1 << n) - 1}
    records = []
    with np.load(EVIDENCE / f"{stem}.npz", allow_pickle=False) as saved:
        bank = {v.tobytes(): i for i, v in enumerate(saved["bank"].astype("<f4"))}
        labels, raw = saved["labels"].tolist(), saved["logits"]
    for h in range(budget, 0, -1):
        live = sorted(x for x in states if any(0 < (x & c) < x for c in columns))
        x, mask = native.inputs(n, [columns] * len(live), h, live)
        sparse = x.copy()
        sparse[:, :, 20:32] = 0
        keys = [[bank[v.tobytes()] for v in y[mask]] for y in (x, sparse)]
        records.append((h, live, (x, sparse), mask, keys))
        states = {
            part for s in live for c in columns if 0 < (s & c) < s for part in (s & c, s & ~c)
        }

    report = {"vectors": sum(len(r[-1][0]) for r in records), "counts": {}, "max_error": 0}
    for name in names:
        actor = model(name, ledger)
        i = labels.index(name)
        limited = int(name.startswith("smol_summary:"))
        decisions = {}
        for h, live, inputs, mask, keys in records:
            scores = actor(torch.from_numpy(inputs[limited]), torch.from_numpy(mask)).numpy()
            error = float(np.abs(scores[mask] - raw[i, keys[limited]]).max())
            ensure(error < 0.001, f"masked forward pass changed for {name}")
            report["max_error"] = max(report["max_error"], error)
            for s, j in zip(live, scores.argmax(-1), strict=True):
                decisions[s, h] = int(j)
        report["counts"][name] = [
            count(n, columns, budget, decisions, force) for force in (False, True)
        ]
    return report


@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ledger = json.loads((RESULTS / "audit/provenance/ledger.json").read_text())["inputs"]
    case = json.loads((EVIDENCE / "apparatus.json").read_text())["handoff"]
    with (EVIDENCE / "handoff.csv").open(encoding="utf8") as source:
        published = {r["policy"]: r for r in csv.DictReader(source) if "init" not in r["policy"]}
    v = run(16, case["columns"], 3, "handoff", published, ledger)
    ensure(len(v["counts"]) == 60 and max(x[1] for x in v["counts"].values()) <= 8, "handoff")
    for i, field in enumerate(("direct", "forced")):
        v[f"changed_{field}"] = sum(
            int(published[k][field]) != counts[i] for k, counts in v["counts"].items()
        )
    out = {"handoff": v}

    for tag, row in json.loads((EVIDENCE / "twins.json").read_text()).items():
        h, n = (4, 24) if "four" in tag else (3, 16)
        all_tests = row["columns"]
        for side, c in zip(("left", "right"), all_tests[-3:-1], strict=True):
            cols = [*all_tests[:-3], c]
            oracle, _, fixed, _ = native.oracle(n, [cols], h, fixed=True)
            ensure(
                oracle[0].tolist() == [row["adaptive"], *row["roots"]] and fixed[0] == row["fixed"],
                "wrong native values",
            )
            names = row["policy"], row["direct_example"]["policy"]
            info = run(n, cols, h, "twins", names, ledger)
            ensure(
                info["counts"][names[1]][0] == row["direct_example"][side + "_direct"],
                "wrong direct count",
            )
            out[tag + "_" + side] = info

    for idx, r in enumerate(json.loads((EVIDENCE / "control.json").read_text())["minimum"]):
        x = r["columns"]
        a, b = r["optimal_before"], r["optimal_after"]
        y = x.copy()
        y[a], y[b] = y[b], y[a]
        values, mask = native.inputs(16, [x, y], 1, [1023, 1023])
        ensure(np.array_equal(mask[0], mask[1]), "mask mismatch")
        diff = np.flatnonzero((values[0, mask[0]] != values[1, mask[1]]).any(0)).tolist()
        ensure(diff == r["changed_coordinates"], "native coordinate discrepancy")
        out[f"changed_{idx}"] = diff
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
