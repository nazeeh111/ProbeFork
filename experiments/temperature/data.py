"""Fresh paired catalogs for crossing the calibration domain with acquisition policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import catalog
from experiments.placement.generate import DATA, earlier, seal
from experiments.unknown.data import ROOT, exclude, require, sha

HERE = Path(__file__).resolve().parent
PROTOCOL = "a3ebd018e999fdb220da3a6ac433c527cb4b19dd52c2ee67e67830018fbbce86"
SPEC = "74171d9da0a6fe4fac333669dde4ef4622e275e7b5f57a1e5ea4b2369670ed1c"
COHORTS = json.loads((HERE/"cohorts.json").read_bytes())
CALIBRATION = ("fit_circuit", "fit_optics")
TEST = ("optics", "circuit", "phase", "homometry")
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
POLICIES = ("smol", "random", "entropy", "rollout")


def plan():
    require(sha(HERE/"PROTOCOL.md") == PROTOCOL and sha(HERE/"cohorts.json") == SPEC,
            "different plan")
    require(tuple(COHORTS) == CALIBRATION+TEST, "invalid stream order")
    require(json.loads((ROOT/"experiments/run.json").read_bytes())["seeds"] == list(SEEDS),
            "unexpected reader roster")


def save_json(path, obj, check):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
    if not path.exists() and not check:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    require(path.read_bytes() == raw, "inconsistent record", path)


def load(root, key):
    plan()
    receipt = json.loads((root/"receipt.json").read_bytes())
    require(receipt["protocol"] == PROTOCOL and receipt["cohorts"] == SPEC, "record plan")
    rows = list(catalog.records(root/f"{key}.jsonl.gz"))
    require(len(rows) == COHORTS[key]["count"] and
            catalog.digest(rows) == receipt["generated"][key]["logical"], "catalog mismatch", key)
    for i, r in enumerate(rows):
        require(r["id"] == f"{key}-{i:05d}", "case order")
        catalog.verify_record(r)
    return rows


def build(folder, check=False):
    plan()
    paths = [*earlier(), *sorted(DATA.glob("*.jsonl.gz"))]
    require(len(paths) == 47, "unexpected inventory")
    seen, systems = exclude(paths)
    print("Earlier systems", len(systems), "table fingerprints", len(seen), flush=True)
    info = dict(protocol=PROTOCOL, cohorts=SPEC, generated={},
                older={p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
    for key, spec in COHORTS.items():
        rows, rejected = [], {}
        for seed in range(spec["start"], spec["start"]+100_000):
            if len(rows) == spec["count"]:
                break
            try:
                row = catalog.example(seed, spec["domain"], spec["mode"], 16, 6, 3, "paired")
            except LookupError:
                rejected[str(seed)] = "missing"
                continue
            if row["system"] in systems or not seen.isdisjoint(row["invariants"].values()):
                rejected[str(seed)] = "collision"
                continue
            catalog.verify_record(row)
            systems.add(row["system"])
            seen.update(row["invariants"].values())
            row.update(id=f"{key}-{len(rows):05d}")
            rows.append(row)
            if len(rows) % 64 == 0 or len(rows) == spec["count"]:
                print(key, len(rows), "systems through seed", seed, flush=True)
        require(len(rows) == spec["count"], "exhausted", key)
        seal(folder/"data", key, rows, check)
        info["generated"][key] = dict(logical=catalog.digest(rows), skipped=rejected,
                                      size=len(rows), last=rows[-1]["seed"])
    save_json(folder/"data/receipt.json", info, check)
    print("Verified", sum(z["size"] for z in info["generated"].values()),
          "systems in six disjoint cohorts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    build(args.folder, args.check)
