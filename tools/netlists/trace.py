"""Replay an archived selector against actual source-simulation bits, one test at a time."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import struct

from probefork import Table, indices, prove, verify

from .controller import LastCheck
from .devices import PEER, require
from .icarus import extract, reconstruct, trace_order
from .systems import RESULTS, ROLES, cases
from .tables import read_archive


def output_stream(folder, design, fault, rows):
    data = gzip.decompress((folder / (design + ".u32.gz")).read_bytes())
    if fault["signal"] == "healthy":
        return struct.unpack_from("<65536I", data)
    meta = json.loads((folder / (design + ".json")).read_text())
    info = json.loads((folder / (design + ".rtl.json")).read_text())
    faults = [(f["signal"], f["stuck"]) for g in meta["classes"] for f in g["aliases"]]
    order = trace_order([r for r in rows if r["design"] == design], info["witnesses"], faults)
    parsed = reconstruct(data, order, meta["outputs"])
    return parsed[fault["signal"], fault["stuck"]]


def inspect(
    folder=RESULTS,
    *,
    identifier="add8u_0FP-pins-000",
    role=None,
    policy="smol:101",
    budget=3,
    truth="rival",
    guard=False,
):
    rows = list(cases(folder))
    row = next((r for r in rows if r["id"] == identifier), None)
    require(row is not None, "unknown case")
    name = row["design"]
    roles = ROLES[row["regime"]]
    if role is None:
        role = roles[0]
    require(role in roles and budget in (3, 4), "invalid scored arm or budget")
    require(truth != "rival" or name in PEER, "no competing implementation")
    actual = PEER[name] if truth == "rival" else name
    healthy = row["groups"].index(0)
    k = healthy if truth in ("healthy", "rival") else int(truth)
    require(0 <= k < 16, "invalid nominal truth")
    fault = row["faults"][k]
    outputs = output_stream(folder, actual, fault, rows)
    nominal = Table(16, row["columns"][role])
    reader = nominal
    tests = list(row["measurements"][role])
    if guard:
        cap = row.get("capability")
        require(cap, "no detector for this case")
        control = LastCheck(nominal, row["peer"][role], cap["bit"])
        reader = control.augmented
        tests.append([1 << cap["pin"], cap["sentinel"], 0])
    d = read_archive(folder / f"{name}-{budget}.npz")
    idx = d["ids"].tolist().index(identifier + "/" + role)
    paths = d["traces"][d["names"].tolist().index(policy), idx]
    require(d["columns"][idx].tolist() == list(nominal.columns), "archived apparatus changed")
    history = ()
    log = []
    while len(history) < budget:
        live = nominal.survivors(history)
        options = {int(paths[i, len(history)]) for i in indices(live)}
        require(len(options) == 1, "private information altered a proposal")
        action = options.pop()
        if action < 0:
            action = None
        if guard:
            action = control.choose(history, budget, action)
        if action is None:
            break
        mask, stim, inv = tests[action]
        bit = extract(outputs, (mask, stim, inv))
        history += ((action, bit),)
        log.append(
            dict(
                test=action,
                stimulus=stim,
                output_mask=mask,
                invert=inv,
                observed=bit,
                surviving_rows=indices(reader.survivors(history)),
            )
        )
        if action == nominal.m:
            break
    verdict = prove(reader, history)
    require(verify(reader, history, verdict, budget=budget), "invalid transcript proof")
    target = 16 if truth == "rival" else k
    if guard or truth != "rival":
        require(target in verdict.candidates, "actual truth lost")
        if truth == "rival":
            require(verdict.candidates == (16,), "missed designated rival")
    return dict(
        id=identifier,
        role=role,
        policy=policy,
        budget=budget,
        guard=guard,
        declared=name,
        actual=actual,
        applied=fault["signal"],
        stuck=None if fault["signal"] == "healthy" else fault["stuck"],
        healthy_row=healthy,
        history=log,
        report=asdict(verdict),
        support_includes_truth=target < reader.n,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--id", dest="identifier", default="add8u_0FP-pins-000")
    parser.add_argument("--role", choices=("ordinary", "left", "right"))
    parser.add_argument("--policy", default="smol:101")
    parser.add_argument("--budget", type=int, choices=(3, 4), default=3)
    parser.add_argument("--truth", default="rival", help="healthy, rival, or row number 0–15")
    parser.add_argument("--guard", action="store_true", help="use the known rival detector")
    try:
        print(json.dumps(inspect(**vars(parser.parse_args())), indent=2))
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
