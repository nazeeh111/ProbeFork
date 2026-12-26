"""Match four input conditions and generate a disjoint placement test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import catalog
from experiments.merge import write_npz
from experiments.placement.generate import DATA, describe, earlier, seal
from experiments.temperature.data import save_json
from experiments.unknown.data import ROOT, exclude, require, sha
from probefork import Table
from probefork.placement import attempt

HERE = Path(__file__).resolve().parent
PROTOCOL = "887f66f8a7663e8caa82505ecef0f2c5a0905ffa204ace8d5d15e8ae7e69286f"
TEMPERATURE = ROOT/"results/temperature/data"
POOLS = ("circuit", "shuffle", "iid", "fixed")
METHODS = ("plan", "sample")
SEEDS = tuple(range(27101, 27125))


def plan():
    require(sha(HERE/"PROTOCOL.md") == PROTOCOL, "different study specification")


def derived(x):
    """Shuffle within tests, remove all gate information, or repeat the same menu."""
    n = len(x)
    require(x.shape == (n, 2, 7) and x.dtype == np.int64 and x.min() >= 0
            and x.max() < 65536, "invalid source array")
    require(np.all((x[:, 0] != x[:, 1]).sum(-1) == 1), "one variable sensor")
    shifts = np.arange(16, dtype=np.int64)
    raw = x[..., None] >> shifts & 1
    idx = np.random.default_rng(261410).permuted(np.broadcast_to(shifts, (n, 1, 7, 16)),
                                               axis=-1)
    shuffled = np.take_along_axis(raw, idx, axis=-1)
    require(np.array_equal(shuffled.sum(-1), raw.sum(-1))
            and np.array_equal(shuffled.prod(1).sum(-1), raw.prod(1).sum(-1)),
            "changed column counts")
    rng = np.random.default_rng(261411)
    iid = np.repeat(rng.integers(65536, size=(n, 1, 7), dtype=np.int64), 2, axis=1)
    j = rng.integers(7, size=n, dtype=np.int64)
    second = rng.integers(65536, size=n, dtype=np.int64)
    first = iid[np.arange(n), 0, j]
    while np.any(same := (first == second)):
        second[same] = rng.integers(65536, size=int(same.sum()), dtype=np.int64)
    iid[np.arange(n), 1, j] = second
    result = dict(circuit=x, shuffle=shuffled @ (1 << shifts), iid=iid,
                  fixed=np.repeat(x[:, :1], 2, axis=1))
    for label in POOLS:
        c = result[label]
        require(c.shape == x.shape and c.dtype == np.int64 and
                np.all((c[:, 0] != c[:, 1]).sum(-1) == int(label != "fixed")), "controls")
    return result


def training(seen, systems):
    rows, rejected = [], {}
    for seed in range(145_000_000, 146_000_000):
        try:
            row = catalog.example(seed, "circuit", "train", 16, 6, 3, "paired")
        except LookupError:
            rejected[str(seed)] = "missing"
            continue
        if row["system"] in systems or not seen.isdisjoint(row["invariants"].values()):
            rejected[str(seed)] = "collision"
            continue
        catalog.verify_record(row)
        row["id"] = f"train-{len(rows):05d}"
        systems.add(row["system"])
        seen.update(row["invariants"].values())
        rows.append(row)
        if len(rows) % 128 == 0:
            print(len(rows), "training systems through seed", seed, flush=True)
        if len(rows) == 1024:
            return rows, rejected
    raise ValueError("exhausted training stream")


def controls(rows):
    original = np.array([[r["columns"][i] for i in ("left", "right")] for r in rows],
                        dtype=np.int64)
    return derived(original)


def transfer(seen, systems):
    ledger, chosen = [], []
    for seed in range(146_000_000, 147_000_000):
        pair, gaps = attempt(seed, "optics", "train")
        line = [seed, list(gaps), "no-qualifying-pair"]
        ledger.append(line)
        if pair is None:
            continue
        row = describe(pair)
        if row["system"] in systems or not seen.isdisjoint(row["invariants"].values()):
            line[-1] = "collision"
            continue
        systems.add(row["system"])
        seen.update(row["invariants"].values())
        line[-1] = f"aperture-{len(chosen):05d}"
        chosen.append(dict(row, id=line[-1], seed=seed))
        if len(chosen) % 32 == 0:
            print(len(chosen), "evaluation pairs through seed", seed, flush=True)
        if len(chosen) == 320:
            return chosen, ledger
    raise ValueError("exhausted placement stream")


def build(folder, temperature=TEMPERATURE, check=False):
    plan()
    prior = [*earlier(), *sorted(DATA.glob("*.jsonl.gz"))]
    new = sorted(temperature.glob("*.jsonl.gz"))
    require(len(prior) == 47 and len(new) == 6, "missing earlier catalogs")
    avoid = {p.relative_to(ROOT).as_posix(): sha(p) for p in prior}
    extra = json.loads((temperature/"receipt.json").read_bytes())
    for path in new:
        label = path.name.partition(".")[0]
        require(catalog.digest(list(catalog.records(path))) == extra["generated"][label]["logical"],
                "calibration catalog", label)
        avoid["results/temperature/data/"+path.name] = sha(path)
    seen, systems = exclude([*prior, *new])
    print("Prior identifiers", len(systems), len(seen), flush=True)
    rows, skipped = training(seen, systems)
    data = folder/"data"
    seal(data, "train", rows, check)
    banks = controls(rows)
    file = data/"inputs.npz"
    require(not check or file.is_file(), "missing training inputs")
    write_npz(file, **banks)
    for conditions in banks.values():
        for arm in conditions.reshape(-1, 7):
            seen.add(catalog.invariant(Table(16, tuple(map(int, arm)))))
    entry = dict(plan=PROTOCOL, prior=avoid, input=sha(file), skipped=skipped,
                 train=catalog.digest(rows), train_seed=rows[-1]["seed"])
    save_json(data/"training.json", entry, check)
    print("Sealed training inputs", sha(data/"training.json"), flush=True)
    cases, ledger = transfer(seen, systems)
    seal(data, "aperture", cases, check)
    seal(data, "ledger", ledger, check)
    receipt = dict(training=sha(data/"training.json"), plan=PROTOCOL, banks=len(ledger),
                   collisions=sum(x[2] == "collision" for x in ledger),
                   aperture=catalog.digest(cases), ledger=catalog.digest(ledger))
    save_json(data/"receipt.json", receipt, check)
    print("Verified", len(cases), "test pairs on", len(ledger), "banks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--temperature", type=Path, default=TEMPERATURE)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    build(args.folder, args.temperature, args.check)
