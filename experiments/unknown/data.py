"""Build and replay matched systems, screening against previous physical libraries."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments import catalog
from probefork import Table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COHORTS = json.loads((HERE/"cohorts.json").read_bytes())
PAIRS = ("left", "right")


def require(ok, *msg):
    if not ok:
        raise ValueError(*msg)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def previous():
    """This list is fixed in the protocol. No training loop reads those samples."""
    for sub in ("datasets", "development", "contexts/challenge", "contexts/data",
                "correspondence/data", "handoff/data", "incentives/data", "incidence/data",
                "pooling/data"):
        files = sorted((ROOT / "results" / sub).glob("*.jsonl.gz"))
        require(len(files), "missing exclusions", sub)
        yield from files


def exclude(paths):
    seen, systems = set(), set()
    for file in paths:
        for r in catalog.records(file):
            if "contexts" in r:
                for v in r["contexts"].values():
                    seen.update(v["invariants"].values())
            elif "invariants" in r:
                seen.update(r["invariants"].values())
            else:
                seen.add(catalog.invariant(Table(16, r["columns"]["random"])))
            if "system" in r:
                systems.add(r["system"])
            else:
                p = r["panel"]
                systems.add(catalog.digest([p["apparatus"],
                                            sorted(p["hypotheses"], key=catalog.canonical)]))
    return seen, systems


def load(path, key):
    rows = list(catalog.records(path))
    require(len(rows) == COHORTS[key]["count"], "incomplete cohort")
    for i, r in enumerate(rows):
        require(r["id"] == f"{key}-{i:05d}", "wrong cohort identity")
        require(r["n"] == 16 and r["m"] == 6 and r["budget"] == 3, "dimensions")
        catalog.verify_record(r)
    return rows


def build(out, check=False):
    paths = list(previous())
    require(len(paths) == 35, "exclusion roster", len(paths))
    seen, systems = exclude(paths)
    print(len(seen), "table invariants and", len(systems), "older systems", flush=True)
    record = dict(exclude={str(p.relative_to(ROOT)): sha(p) for p in paths},
                  cohorts=sha(HERE / "cohorts.json"), generated={})
    options = dict(kind="paired", budget=3, n=16, m=6)
    for key, spec in COHORTS.items():
        p = out / "data" / (key+".jsonl.gz")
        expected = list(catalog.records(p)) if p.exists() or check else None
        items = []
        missing, collision = [], []
        for offset in range(100_000):
            if len(items) == spec["count"]:
                break
            seed = spec["start"]+offset
            try:
                item = catalog.example(seed, spec["domain"], spec["mode"], **options)
            except LookupError:
                missing.append(seed)
                continue
            if item["system"] in systems or any(k in seen for k in item["invariants"].values()):
                collision.append(seed)
                continue
            i = len(items)
            item.update(id=f"{key}-{i:05d}")
            if expected is not None:
                require(catalog.canonical(expected[i]) == catalog.canonical(item),
                        "panel mismatch", item["id"])
            systems.add(item["system"])
            seen.update(item["invariants"].values())
            items.append(item)
            if (i+1) % 64 == 0:
                print(key, i+1, seed, flush=True)
        require(len(items) == spec["count"], "exhausted generation", key)
        if expected is None:
            catalog.pack(p, items)
        archived = load(p, key)
        require(catalog.digest(items) == catalog.digest(archived), "changed cohort", key)
        record["generated"][key] = dict(logical=catalog.digest(items), unmatched=missing,
                                        collision=collision)
    dest = out / "data" / "receipt.json"
    if not check and not dest.exists():
        with dest.open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
    require(record == json.loads(dest.read_bytes()), "cohort receipt mismatch")
    print("All cohorts and full device outputs verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.folder, args.check)
