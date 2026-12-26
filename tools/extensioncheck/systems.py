"""Reconstruct the exclusion sets and independently replay every aperture attempt."""

import numpy as np

from tools.placementcheck.data import DEFAULT, read, register, source, specifications
from tools.placementcheck.physical import validate
from tools.structurecheck import ROOT, digest, equal, fingerprint, logical, require
from tools.structurecheck.systems import OPTICS, controls, exclusions, placement_stream
from tools.unknowncheck.physical import distance, inspect, raw_words

from . import DESIGN, SOURCE, read_json

PREVIOUS = {
    "train.jsonl.gz": "ab5d5440b2517009aaef771950be71854f823bfe28d3ef011f4ad703aa9f2a25",
    "aperture.jsonl.gz": "a62cca820af4632ba07fb5f25a18956d722c12053baf7fe3823c486cd37325d9",
    "inputs.npz": "ce96370f9145dd0addb8df774da6a1880f41de199673bf5a686588a34e87babd",
}
TEMPERATURE = ROOT / "results/temperature"


def manifest():
    # Derive paths from the pinned prior study, never from a new receipt.
    files = source(DEFAULT)["exclude"]
    for name, expected in files.items():
        require(digest(ROOT / name) == expected, "earlier catalog changed", name)
    for folder, spec in (
        (DEFAULT, specifications()),
        (TEMPERATURE, read_json(ROOT / "experiments/temperature/cohorts.json")),
        (SOURCE, ("train", "aperture")),
    ):
        for name in spec:
            path = folder / "data" / (name + ".jsonl.gz")
            files[path.relative_to(ROOT).as_posix()] = digest(path)
    require(len(files) == 55, "catalog count")
    for name, expected in PREVIOUS.items():
        require(digest(SOURCE / "data" / name) == expected, "source input changed", name)
    return files


def previous():
    devices, menus, prior = exclusions(TEMPERATURE)
    circuits = read(SOURCE / "data/train.jsonl.gz")
    optics = read(SOURCE / "data/aperture.jsonl.gz")
    require(len(circuits) == 1024 and len(optics) == 320, "prior catalog sizes")
    for row in circuits:
        inspect(row)
        require(register(row, devices, menus), "prior circuit overlap", row["id"])
    columns = np.array([[r["columns"][k] for k in ("left", "right")] for r in circuits])
    pools = controls(columns)
    with np.load(SOURCE / "data/inputs.npz", allow_pickle=False) as actual:
        require(sorted(actual.files) == sorted(pools), "pool names")
        for name, bank in pools.items():
            equal(actual[name], bank, name)
            require(actual[name].dtype == np.int64, "pool precision", name)
            menus.update(distance(raw_words(16, row.tolist()), 7) for row in bank.reshape(-1, 7))
    for row in optics:
        validate(row, OPTICS)
        require(register(row, devices, menus), "prior optical overlap", row["id"])
    report = {
        "catalogs": prior["catalogs"] + 2,
        "devices": len(devices),
        "menus": len(menus),
        "controls": fingerprint(pools),
    }
    return devices, menus, report


def inputs(folder):
    receipt = read_json(folder / "receipt.json")
    rows = read(folder / "aperture.jsonl.gz")
    ledger = read(folder / "ledger.jsonl.gz")
    require(len(rows) == 320, "deployment count")
    expected = {
        "design": DESIGN,
        "prior": manifest(),
        "script": digest(ROOT / "experiments/extension/data.py"),
        "aperture": logical(rows),
        "ledger": logical(ledger),
        "banks": len(ledger),
        "rejected": sum(entry[-1] == "collision" for entry in ledger),
    }
    require(logical(receipt) == logical(expected), "deployment input receipt")
    return rows, ledger, {**expected, "prior": logical(expected["prior"])}


def reconstruct(folder):
    rows, ledger, records = inputs(folder)
    devices, menus, prior = previous()
    print("Reconstructed all exclusions and four training banks.", flush=True)
    measured, collisions = placement_stream(rows, ledger, devices, menus, start=147000000)
    require(len(collisions) == records["rejected"], "collision count")
    return measured, {
        "records": records,
        "prior": prior,
        "collisions": collisions,
        "feasible": sum(len(entry[1]) for entry in ledger),
        "pairs": len(rows),
        "measured": fingerprint({"columns": measured}),
    }
