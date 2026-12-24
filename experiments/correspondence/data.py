"""Hold out joint diagnostic problems without accessing any learned policies."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments import catalog
from probefork import Table
from tools.optical_replay import replay
from tools.joint.study import DATA, ROOT, digest, emit, json_text, require

from experiments.incentives.data import exclusions, parents

HERE = Path(__file__).resolve().parent

PROTOCOL = "512c4521e805fdc0d73e8c1f7894b3de3adbf5ac23625e8423d5c35167803a50"
SPEC = json.loads((HERE / "panels.json").read_text())
MODES = ("own", "aligned", "shuffled", "averaged")


def plan():
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "correspondence protocol changed")
    require(
        digest(HERE / "panels.json")
        == "6d82d6aeab62ca3941294e4d0ab90f6e11d9e7694e6cc71ae1abd6020c013125",
        "optical panels changed",
    )
    return PROTOCOL


def load(folder, name):
    import numpy as np

    path = folder / "data" / f"{name}.jsonl.gz"
    status = json.loads((folder / "cohorts.json").read_text())
    require(status["panels"][name]["archive"] == digest(path), "altered evaluation data")
    rows = list(catalog.records(path))
    require(len(rows) == SPEC[name]["count"], "missing families")
    return 16, np.array([[r["columns"][a] for a in ("left", "right")] for r in rows], np.uint32)


def verify(folder, generate):
    plan()
    files = parents() + sorted((DATA.parent / "incentives/data").glob("*.jsonl.gz"))
    require(len(files) == 24, "missing exclusion population")
    seen = set()
    systems = set()
    source = list(exclusions(files))
    require(len(source) == 10128, "unexpected earlier population size")

    def remember(row):
        systems.add(row["system"])
        seen.update(row["invariants"].values())

    for r in source:
        remember(r)

    obs = {}
    excluded = folder / "progress" / "old.jsonl.gz"
    used = [excluded]
    if generate:
        if excluded.exists():
            require(list(catalog.records(excluded)) == source, "different prior populations")
        else:
            catalog.pack(excluded, source)
    for name, cfg in SPEC.items():
        data = folder / "data"
        if generate:
            catalog.create(data, name, cfg, used)
        path = data / f"{name}.jsonl.gz"
        previous = cfg["start"] - 1
        bits = 0
        raw = sha256()
        count = 0
        for i, row in enumerate(catalog.records(path)):
            require(
                all(row[k] == cfg[k] for k in ("kind", "domain", "mode", "n", "m", "budget"))
                and row["id"] == f"{name}-{i:05d}",
                "panel identity",
            )
            require(previous < row["seed"] < cfg["start"] + 100_000, "seed order")
            previous = row["seed"]
            require(
                row["system"] not in systems and seen.isdisjoint(row["invariants"].values()),
                "overlap with earlier library",
            )
            remember(row)
            catalog.verify_record(row)
            for arm, panel in catalog.panels(row).items():
                physical = replay(panel.as_dict())
                expected = Table(row["n"], tuple(row["columns"][arm])).rows()
                require([list(x) for x in expected] == physical, "independent optical check")
                bits += sum(map(len, physical))
            raw.update((catalog.canonical(row) + "\n").encode("utf8"))
            count += 1
        require(count == cfg["count"], "incomplete panel")
        obs[name] = dict(
            rows=count, last=previous, archive=digest(path), data=raw.hexdigest(), bits=bits
        )
        used.append(path)
        print(name, obs[name], flush=True)
    record = dict(
        protocol=PROTOCOL,
        inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        earlier=len(source),
        panels=obs,
    )
    if generate:
        emit(folder / "cohorts.json", json_text(record))
    else:
        require(
            json.loads((folder / "cohorts.json").read_text()) == record, "cohort receipt failed"
        )
    return obs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    verify(args.folder, args.generate)
