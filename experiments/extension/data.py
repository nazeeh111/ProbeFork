"""Select the next conflict population without consulting fitted policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import catalog
from experiments.placement.generate import describe, seal
from experiments.structure.data import controls, plan as source_plan
from experiments.temperature.data import save_json
from experiments.unknown.data import ROOT, exclude, require, sha
from probefork import Table
from probefork.placement import attempt

HERE = Path(__file__).resolve().parent
SOURCE = ROOT/"results/structure"
DESIGN = "f9769d6750ba0480ba5f00cce029e0ab685d3bd0a55f3a526db35c42df52241a"
START, SIZE = 147_000_000, 320


def plan():
    source_plan()
    require(sha(HERE/"PROTOCOL.md") == DESIGN, "changed follow-up specification")


def exclusions():
    plan()
    data = SOURCE/"data"
    inputs = json.loads((data/"training.json").read_bytes())
    receipt = json.loads((data/"receipt.json").read_bytes())
    require(sha(data/"training.json") == receipt["training"]
            and sha(data/"inputs.npz") == inputs["input"], "source record")
    manifest = dict(inputs["prior"])
    require(len(manifest) == 53 and all(sha(ROOT/p) == h for p, h in manifest.items()),
            "missing or different prior system catalogs")
    for key, entry in (("train", inputs), ("aperture", receipt)):
        path = data/(key+".jsonl.gz")
        rows = list(catalog.records(path))
        require(catalog.digest(rows) == entry[key], key)
        manifest[path.relative_to(ROOT).as_posix()] = sha(path)
    seen, systems = exclude([ROOT/key for key in manifest])
    banks = controls(list(catalog.records(data/"train.jsonl.gz")))
    with np.load(data/"inputs.npz", allow_pickle=False) as arrays:
        require(set(arrays) == set(banks), "training pools")
        for key, bank in banks.items():
            require(np.array_equal(bank, arrays[key]), key)
            for arm in bank.reshape(-1, 7):
                seen.add(catalog.invariant(Table(16, tuple(map(int, arm)))))
    return seen, systems, manifest


def select(seen, systems, *, start=START, size=SIZE, generate=attempt, encode=describe):
    cases, ledger = [], []
    for seed in range(start, start+1_000_000):
        pair, margins = generate(seed, "optics", "train")
        line = [seed, list(margins), "no-qualifying-pair"]
        ledger.append(line)
        if pair is None:
            continue
        row = encode(pair)
        fingerprint = row["invariants"].values()
        if row["system"] in systems or not seen.isdisjoint(fingerprint):
            line[-1] = "collision"
            continue
        systems.add(row["system"])
        seen.update(fingerprint)
        line[-1] = f"aperture-{len(cases):05d}"
        cases.append(dict(row, id=line[-1], seed=seed))
        if len(cases) % 32 == 0:
            print(len(cases), "pairs through", seed, flush=True)
        if len(cases) == size:
            return cases, ledger
    raise ValueError("exhausted seed stream")


def build(folder, check):
    seen, systems, prior = exclusions()
    print("Excluded", len(systems), "identifiers and", len(seen), "signatures", flush=True)
    cases, ledger = select(seen, systems)
    data = folder/"data"
    seal(data, "aperture", cases, check)
    seal(data, "ledger", ledger, check)
    record = dict(design=DESIGN, prior=prior, script=sha(Path(__file__)),
                  banks=len(ledger), rejected=sum(r[2] == "collision" for r in ledger),
                  aperture=catalog.digest(cases), ledger=catalog.digest(ledger))
    save_json(data/"receipt.json", record, check)
    print("Verified", len(cases), "pairs on", len(ledger), "candidate banks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.folder, args.check)
