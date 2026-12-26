"""Generate the paired sensor arrangements and the complete inclusion ledger."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

from experiments import catalog
from experiments.unknown.data import ROOT, exclude, previous, require, sha
from probefork.placement import Placement, attempt

HERE = Path(__file__).resolve().parent
COHORTS = json.loads((HERE / "cohorts.json").read_bytes())
DATA = ROOT / "results" / "placement" / "data"


def earlier():
    paths = [*previous(), *sorted((ROOT/"results/unknown/data").glob("*.jsonl.gz"))]
    require(len(paths) == 41, "earlier catalog inventory")
    return paths


def unpack(record):
    """Reconstruct both alternative measurements against the same apparatus."""
    p = Placement.from_dict(record["placement"])
    require(catalog.canonical(p.as_dict()) == catalog.canonical(record["placement"]),
            "serialization changed")
    return p


def describe(p):
    tables = p.tables()
    raw = p.as_dict()
    base = raw["base"]
    return dict(placement=raw, columns={k: t.columns for k, t in tables.items()},
                invariants={k: catalog.invariant(t) for k, t in tables.items()},
                system=catalog.digest([base["apparatus"],
                                       sorted(base["hypotheses"], key=catalog.canonical)]),
                forced=p.check())


def verify(row):
    fresh = describe(unpack(row))
    require(all(catalog.canonical(row[k]) == catalog.canonical(v) for k, v in fresh.items()),
            "inconsistent physical record", row.get("id"))


def load(key, folder=DATA, recheck=True):
    rows = list(catalog.records(folder / (key+".jsonl.gz")))
    expected = json.loads((folder/"receipt.json").read_bytes())["generated"][key]
    require(len(rows) == COHORTS[key]["count"] and catalog.digest(rows) == expected["logical"],
            "placement digest", key)
    for i, record in enumerate(rows):
        require(record["id"] == f"{key}-{i:05d}", "out of order", key)
        if recheck:
            verify(record)
    return rows


def search(arg):
    name, seed = arg
    spec = COHORTS[name]
    started = process_time()
    p, gaps = attempt(seed, spec["domain"], spec["mode"])
    result = describe(p) if p is not None else None
    return seed, gaps, result, process_time()-started


def seal(folder, name, records, check):
    path = folder/(name+".jsonl.gz")
    if not check and not path.exists():
        catalog.pack(path, records)
    require(catalog.digest(list(catalog.records(path))) == catalog.digest(records),
            "mismatched release", path)


def build(out, jobs=1, check=False):
    require(1 <= jobs <= 32, "positive worker count up to 32")
    paths = earlier()
    seen, systems = exclude(paths)
    report = dict(exclude={str(p.relative_to(ROOT)): sha(p) for p in paths},
                  cohorts=sha(HERE/"cohorts.json"), plan=sha(HERE/"DATA.md"),
                  generated={})
    print("Previous", len(systems), "systems and", len(seen), "table signatures")
    data = out/"data"
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for key, spec in COHORTS.items():
            start = spec["start"]
            ledger, chosen = [], []
            duration = 0.0
            batch = 32 * jobs
            while len(chosen) < spec["count"]:
                lo = start+len(ledger)
                require(lo+batch < start+1000000, "candidate stream exhausted", key)
                tasks = ((key, s) for s in range(lo, lo+batch))
                for seed, gaps, row, seconds in pool.map(search, tasks, chunksize=4):
                    duration += seconds
                    if len(chosen) == spec["count"]:
                        continue
                    require(seed == start+len(ledger), "nonsequential bank")
                    record = [seed, list(gaps), None]
                    ledger.append(record)
                    if row is None:
                        continue
                    if row["system"] in systems or not seen.isdisjoint(row["invariants"].values()):
                        record[2] = "collision"
                        continue
                    systems.add(row["system"])
                    seen.update(row["invariants"].values())
                    record[2] = f"{key}-{len(chosen):05d}"
                    chosen.append(dict(row, id=record[2], seed=seed))
                    if len(chosen) % 32 == 0:
                        print(key, len(chosen), "on", len(ledger), "banks",
                              round(duration, 3), "summed CPU seconds", flush=True)
            seal(data, key, chosen, check)
            seal(out/"ledger", key, ledger, check)
            report["generated"][key] = dict(logical=catalog.digest(chosen),
                                            ledger=catalog.digest(ledger), banks=len(ledger),
                                            feasible=sum(len(t[1]) for t in ledger),
                                            collisions=sum(t[2]=="collision" for t in ledger))
    path = data/"receipt.json"
    if not check and not path.exists():
        with path.open("x") as out_file:
            json.dump(report, out_file, sort_keys=True, indent=2)
            out_file.write("\n")
    require(report == json.loads(path.read_bytes()), "receipt mismatch")
    print("Reconstructed all selected instruments and checked every ledger.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.folder, args.jobs, args.check)
