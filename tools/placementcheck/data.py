"""Read only the specified device catalogs and construction ledgers."""

from __future__ import annotations

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from tools.unknowncheck.inputs import canonical, checked, digest, unique
from .forest import require
from .sampler import challenge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments" / "placement"
DEFAULT = ROOT / "results" / "placement"
PLAN = "1f97f613963cef82c682d0a3eacecaa39378ebe4301d06061a62790df4c49ce8"
RECEIPT = "9d6cf6c6fe474d18cb6f7b5ac17838c14c5ad11d2d2fb4eac5268520a7f20764"
COHORTS = "05cf28f3b14e315ca4e080da09ab23b4c17f11bd3b30a219fb816df7b6de99b6"


def specifications():
    checked(EXP / "DATA.md", PLAN)
    return json.loads(checked(EXP / "cohorts.json", COHORTS), object_pairs_hook=unique)


def source(root):
    receipt = json.loads(checked(root / "data/receipt.json", RECEIPT), object_pairs_hook=unique)
    require(receipt["plan"] == PLAN and receipt["cohorts"] == COHORTS, "incorrect plan or cohorts")
    require(set(receipt["generated"]) == set(specifications()), "cohort list differs")
    return receipt


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        return [json.loads(line, object_pairs_hook=unique) for line in fp]


def rows(root, name):
    spec = specifications()[name]
    dataset = read(root / "data" / (name + ".jsonl.gz"))
    ledger = read(root / "ledger" / (name + ".jsonl.gz"))
    require(len(dataset) == spec["count"], "incomplete cohort")
    description = audit(dataset, ledger, spec, name)
    require(description == source(root)["generated"][name], "cohort digest", name)
    return dataset, ledger, description


def audit(dataset, ledger, spec, name):
    """Verify selection before checking the supplied digests."""
    selected = 0
    for k, entry in enumerate(ledger):
        seed, gaps, tag = entry
        require(seed == k + spec["start"] and type(seed) is int, "seed order", name, k)
        require(
            type(gaps) is list
            and len(gaps) <= 6
            and not any(gaps[:-1])
            and all(type(g) is int and 0 <= g <= 4 for g in gaps),
            "screening sequence",
        )
        if not gaps or not gaps[-1]:
            require(tag is None, "unqualified placement accepted")
            continue
        if tag == "collision":
            continue
        require(selected < len(dataset), "excess selected device")
        row = dataset[selected]
        require(
            row["id"] == tag == f"{name}-{selected:05d}"
            and type(row["seed"]) is int
            and row["seed"] == seed,
            "record order",
        )
        require(gaps[-1] == challenge(*row["forced"]), "wrong selected gap", tag)
        selected += 1
    require(selected == len(dataset) and ledger[-1][-1] == dataset[-1]["id"], "selection boundary")
    description = dict(
        logical=digest(dataset),
        ledger=digest(ledger),
        banks=len(ledger),
        feasible=sum(len(t[1]) for t in ledger),
        collisions=sum(t[2] == "collision" for t in ledger),
    )
    return description


def earlier(root):
    """Rebuild all previous table signatures and verify the ordered file roster."""
    from tools.unknowncheck.physical import distance, raw_words, system

    folders = (
        "datasets",
        "development",
        "contexts/challenge",
        "contexts/data",
        "correspondence/data",
        "handoff/data",
        "incentives/data",
        "incidence/data",
        "pooling/data",
        "unknown/data",
    )
    files = [p for sub in folders for p in sorted((ROOT / "results" / sub).glob("*.jsonl.gz"))]
    require(len(files) == 41, "exclusion roster")
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}
    require(hashes == source(root)["exclude"], "source catalogs changed")
    devices, cuts = set(), set()
    for p in files:
        for obj in read(p):
            entries = obj["contexts"].values() if "contexts" in obj else [obj]
            for rec in entries:
                base = rec["family"]["base"] if "family" in rec else rec["panel"]
                identity = system(base)
                if "system" in obj:
                    require(identity == obj["system"], "prior device signature", p.name)
                devices.add(identity)
                for key, vals in rec["columns"].items():
                    sig = distance(raw_words(obj["n"], vals), len(vals))
                    if "invariants" in rec:
                        require(sig == rec["invariants"][key], "prior table signature", p.name)
                    cuts.add(sig)
    require((len(devices), len(cuts)) == (14480, 51245), "prior signatures changed")
    return devices, cuts


def register(row, devices, cuts):
    keys = set(row["invariants"].values())
    if row["system"] in devices or not keys.isdisjoint(cuts):
        return False
    devices.add(row["system"])
    cuts.update(keys)
    return True


def report(obj, path, printing):
    if printing:
        print(json.dumps(obj, sort_keys=True, indent=2))
    else:
        saved = json.loads((HERE / path).read_bytes(), object_pairs_hook=unique)
        require(canonical(obj) == canonical(saved), "receipt differs", path)


def counter(hist):
    return {str(k): int(n) for k, n in sorted(Counter(hist).items())}
