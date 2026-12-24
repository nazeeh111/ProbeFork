"""Generate and independently verify all joint reports for the new cohorts.

Greedy evaluation traverses the response tree without access to a truth
index. The action checker instead follows each truth's recorded history
using cached integer weights and a second implementation of the policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.joint import replay
from tools.joint.certify import report_conditions, counterexample
from tools.joint.evaluate import panel_archives
from tools.joint.portable import deployment, JointPolicy
from tools.joint.signals import csv_text
from tools.joint.study import (
    BUDGETS,
    SEEDS,
    STEPS,
    archive,
    arrays,
    digest,
    emit,
    json_text,
    require,
)
from tools.joint.tables import check_trace
from .data import MODES, SPEC, load, plan

METHODS = (*MODES, "initial")


def checkpoints(folder, seed):
    saved = {}
    for mode in MODES:
        file = folder / "training" / f"{mode}-{seed}.json"
        data = json.loads(file.read_text())
        c = data["config"]
        require(
            (c["mode"], c["seed"], c["steps"], c["protocol"]) == (mode, seed, STEPS, plan()),
            "checkpoint identity",
        )
        require(data["archive"] == digest(file.with_suffix(".npz")), "altered training archive")
        if saved:
            require(data["initial"] == saved[MODES[0]]["initial"], "different initializations")
        require(data["progress"][-1]["parameters"] == data["weights"], "inconsistent checkpoint")
        saved[mode] = data
    return {**{k: v["weights"] for k, v in saved.items()}, "initial": saved[MODES[0]]["initial"]}


def check_reporters(params, seed):
    checks = []
    for mode, weights in params.items():
        margins = report_conditions(weights)
        fail, value = counterexample(weights)
        require(fail == "none" or min(margins.values()) <= 0, "ambiguous certificate")
        checks.append(
            dict(
                seed=seed,
                mode=mode,
                universal=int(fail == "none"),
                failure=fail,
                size_or_mismatch=value,
                **{key: str(val) for key, val in margins.items()},
            )
        )
    return checks


def format_support(columns, n):
    raw = list(map(int, columns))
    words = tuple(sum(((c >> i) & 1) << j for j, c in enumerate(raw)) for i in range(n))
    keep = tuple(tuple(i for i in range(n) if c >> i & 1) for c in raw)
    return words, keep


def check_agents(raw, design, records):
    """Recompute all choices, claims and grades using the independent actor."""
    decisions = reports = 0
    for i, method in enumerate(METHODS):
        agent = replay.CrossCheck(records[method], blind=False)
        for j, pair in enumerate(design):
            for arm, support in enumerate(pair):
                for k, h in enumerate(BUDGETS):
                    idx = (i, j, arm, k)
                    claimed = zip(
                        *(raw[name][idx].tolist() for name in ("masks", "claims", "reward")),
                        strict=True,
                    )
                    p, q = replay.traces(agent, support, h, raw["purchase"][idx].tolist(), claimed)
                    decisions += p
                    reports += q
    return dict(episodes=raw["reward"].size, decisions=decisions, reports=reports)


def run(folder, seeds, *, check):
    plan()
    panels = {name: load(folder, name) for name in SPEC}
    designs = {
        name: [tuple(format_support(c, n) for c in row) for row in systems]
        for name, (n, systems) in panels.items()
    }
    certificates = []
    for seed in seeds:
        params = checkpoints(folder, seed)
        checks = check_reporters(params, seed)
        certificates.extend(checks)
        f = folder / "deploy" / f"{seed}.json"
        if check:
            records = json.loads(f.read_text())
            require(
                set(records) == set(params)
                and all(records[k]["params"] == v for k, v in params.items()),
                "different deployment",
            )
        else:
            records = {k: deployment(v) for k, v in params.items()}
            emit(f, json_text(records))
        policies = {k: JointPolicy(records[k]) for k in METHODS}
        verify = {}
        for name, (n, systems) in panels.items():
            path = folder / "evaluation" / f"{name}-{seed}.npz"
            if not check and not path.exists():
                archive(path, seed=np.array(seed, np.int64), **panel_archives(policies, n, systems))
            raw = arrays(path)
            scores = check_trace(raw, systems, n, seed, methods=METHODS)
            for i, r in enumerate(checks):
                if r["universal"]:
                    require(scores["valid"][i].all(), "certified reader made an invalid claim")
            replay_counts = check_agents(raw, designs[name], records)
            verify[name] = dict(**replay_counts, sha256=digest(path))
            print(seed, name, verify[name]["episodes"], "trials", flush=True)
        target = folder / "replay" / f"{seed}.json"
        if check:
            require(json.loads(target.read_text()) == verify, "different replay result")
        else:
            emit(target, json_text(verify))
    if tuple(seeds) == SEEDS:
        target = folder / "tables" / "readers.csv"
        text = csv_text(certificates)
        if check:
            require(target.read_text() == text, "report conditions changed")
        else:
            emit(target, text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    p.add_argument("--check", action="store_true", help="replay saved choices without writing")
    opts = p.parse_args()
    run(opts.folder, opts.seeds or SEEDS, check=opts.check)
