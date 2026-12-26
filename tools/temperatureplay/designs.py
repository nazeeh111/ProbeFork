"""Validate eligibility and all physical readings before using any trajectories."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from tools import check_contexts as old
from tools.creditcheck.population import verify_masks
from tools.placementcheck import data as prior
from tools.placementcheck.physical import apparatus
from tools.unknowncheck import physical
from tools.unknowncheck.inputs import checked, digest, require, unique

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "results" / "temperature"
EXP = ROOT / "experiments" / "temperature"
PROTOCOL = "a3ebd018e999fdb220da3a6ac433c527cb4b19dd52c2ee67e67830018fbbce86"
COHORTS = "74171d9da0a6fe4fac333669dde4ef4622e275e7b5f57a1e5ea4b2369670ed1c"
RUN = "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99"
ARMS = ("left", "right")
POLICIES = ("smol", "random", "entropy", "rollout")
SEEDS = old.SEEDS


def plan():
    checked(EXP / "PROTOCOL.md", PROTOCOL)
    specs = json.loads(checked(EXP / "cohorts.json", COHORTS), object_pairs_hook=unique)
    run = json.loads(checked(EXP.parent / "run.json", RUN), object_pairs_hook=unique)
    require(tuple(run["seeds"]) == SEEDS and run["horizons"] == [3, 4], "changed roster")
    return specs


def verify_receipt(receipt, specs, files):
    require(set(receipt) == {"protocol", "cohorts", "older", "generated"}, "receipt fields")
    require(receipt["protocol"] == PROTOCOL and receipt["cohorts"] == COHORTS, "plan hashes")
    require(receipt["older"] == files, "exclusion file hashes")
    require(set(receipt["generated"]) == set(specs), "cohort list")


def exclusions():
    """Recompute physical identities and column signatures in all 47 previous files."""
    systems, signatures = prior.earlier(prior.DEFAULT)
    receipt = prior.source(prior.DEFAULT)
    files = dict(receipt["exclude"])
    for key in prior.specifications():
        path = prior.DEFAULT / "data" / f"{key}.jsonl.gz"
        files[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
        records = prior.read(path)
        require(digest(records) == receipt["generated"][key]["logical"], "placement data", key)
        for record in records:
            require(
                physical.system(record["placement"]["base"]) == record["system"],
                "placement identity",
            )
            stamps = {k: old.invariant(v) for k, v in record["columns"].items()}
            require(stamps == record["invariants"] and len(stamps) == 5, "placement tables")
            require(prior.register(record, systems, signatures), "placement overlap")
    require(len(files) == 47, "wrong exclusion inventory")
    return systems, signatures, files


def device(row, spec):
    """Recompute the 9 distinct readings and check all 27 serialized columns."""
    require(row["domain"] == spec["domain"] and row["mode"] == spec["mode"], "population")
    require(
        (row["kind"], row["budget"], row["n"], row["m"]) == ("paired", 3, 16, 6),
        "instrument shape",
    )
    require(
        set(row["columns"]) == set(row["invariants"]) == {"base", "control", *ARMS},
        "menu inventory",
    )
    panel, _ = physical.flatten(row)
    apparatus(panel, spec)
    require(all(type(v) is int and v in (0, 1) for v in panel["invert"]), "polarity")
    if spec["domain"] == "circuit":
        # Also check output functions and stimuli over all 256 primary input vectors.
        old.validate_family(row, "circuit", 6, row["family"]["slot"])
    else:
        require(all(not any(p["ref"]) for p in panel["probes"][:6]), "base phase offset")
        if spec["mode"] == "mechanism":
            masks = {frozenset(map(tuple, m["sites"])) for m in panel["hypotheses"]}
            require(len(masks) == 16, "duplicate signed aperture")
            pairs = 0
            for m in masks:
                twin = frozenset((-x, -y, w) for x, y, w in m)
                if twin in masks and sorted(m) < sorted(twin):
                    pairs += 1
            require(2 <= pairs <= 4, "signed inversion pairs")
        else:
            kind = "homometric" if spec["mode"] == "structure" else "fresh"
            verify_masks(panel, kind)
    return physical.inspect(row)


def seed_order(key, spec, ledger):
    """The ledger maps skipped seed numbers (decimal strings) to reasons."""
    require(set(ledger) == {"size", "last", "logical", "skipped"}, "cohort fields", key)
    n, start = spec["count"], spec["start"]
    require(type(ledger["size"]) is int and n == ledger["size"], "cohort size", key)
    skipped = ledger["skipped"]
    require(
        isinstance(skipped, dict) and all(v in ("missing", "collision") for v in skipped.values()),
        "skip reason",
        key,
    )
    last = ledger["last"]
    require(type(last) is int and last == start + n + len(skipped) - 1, "selection boundary", key)
    seeds = [i for i in range(start, last + 1) if str(i) not in skipped]
    require(len(seeds) == n and seeds[-1] == last, "unaccounted seed", key)
    return seeds


def cohort(root, key, spec, ledger, systems, signatures):
    seeds = seed_order(key, spec, ledger)
    path = root / "data" / f"{key}.jsonl.gz"
    records = prior.read(path)
    n = spec["count"]
    require(n == len(records), "cohort size", key)
    require(ledger["logical"] == digest(records), "catalog hash", key)
    stamps = []
    for i, (r, seed) in enumerate(zip(records, seeds, strict=True)):
        require(type(r["seed"]) is int and r["seed"] == seed, "seed order", key, i)
        require(r["id"] == f"{key}-{i:05d}", "record order", key, i)
        stamps.append(device(r, spec))
        require(prior.register(r, systems, signatures), "device or invariant overlap", r["id"])
    return records, {
        "catalog": digest(records),
        "physical": digest(stamps),
        "systems": n,
        "skipped": dict(Counter(ledger["skipped"].values())),
        "distinct_positions": n * 16 * 9,
        "saved_positions": n * 16 * 27,
    }
