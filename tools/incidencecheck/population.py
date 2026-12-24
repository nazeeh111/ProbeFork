"""Check design inputs, exclusions and physical predictions with no neural scoring."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from tools.handoffcheck.population import STREAMS, physical, prior
from tools.pairaudit.cohorts import digest, encode, fingerprints, raw, records, words

from . import require

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "experiments/incidence/cohorts.json"
STREAM = {
    "aperture": "537bfa80ca66184572f3d37c412ac8f8e89a796ccd38e491ca3429f710d3e3fd",
    "phase": "0d33ca99a1323e39a8fc91656747fbbcbd3578353985c3d49d07c28a746fd1cd",
    "adder": "551a46fd4c351fd15da0fa89129eb8aab690825bb8430a1549eb94c3e6949e0e",
}


def preceding():
    """The original sixteen files precede three handoff cohorts in filename order."""
    pins, systems, keys = prior()
    files = sorted((ROOT / "results/handoff/data").glob("*.jsonl.gz"))
    require(len(files) == 3, "handoff population")
    digests = {"datasets/" + name: h for name, h in pins}
    for file in files:
        logical = sha256()
        for row in records(file):
            logical.update(encode(row) + b"\n")
            apparatus, hashes = fingerprints(row)
            require(apparatus not in systems and keys.isdisjoint(hashes), "handoff overlap")
            systems.add(apparatus)
            keys.update(hashes)
        require(logical.hexdigest() == STREAMS[file.name.split(".")[0]], "handoff input")
        pins.append((file.name, raw(file)))
        digests["data/" + file.name] = raw(file)
    require(len(systems) == 9232 and len(pins) == 19, "previous catalogs")
    return pins, systems, keys, digests


def generate_at(spec, seed):
    # Only the original physical generator is used. No catalog selection code.
    from probefork.generate import generate

    stats = {}
    family = generate(seed, n=16, m=6, domain=spec["domain"], mode=spec["mode"], stats=stats)
    return family, stats


def rejected(cohort, spec, seed, systems, keys):
    """For each skipped seed, regenerate the candidate and test its actual conflict."""
    fam, _ = generate_at(spec, seed)
    panels = {
        k: list(getattr(fam, k).compile().columns) for k in ("base", "left", "right", "control")
    }
    row = {"family": fam.as_dict(), "columns": panels}
    physical(row, cohort)
    unit = row["family"]["base"]
    identity = digest([unit["apparatus"], sorted(unit["hypotheses"], key=encode)])
    collisions = []
    for role, c in panels.items():
        t = words(c)
        distances = sorted(sorted((x ^ y).bit_count() for x in t) for y in t)
        if digest([len(c), distances]) in keys:
            collisions.append(role)
    require(identity in systems or collisions, f"unexplained exclusion {cohort} {seed}")
    return {"seed": seed, "same_system": identity in systems, "same_signatures": collisions}


def catalogs(folder, *, regenerate=False):
    require(
        raw(SPEC) == "d40a9bd70f5ef2e26dbb3f11f7e2ae668ecf98885919d97ae51113366bf343f6",
        "cohort plan",
    )
    specs = json.loads(SPEC.read_bytes())
    pins, systems, keys, digests = preceding()
    pools = {}
    summary = {"prior_systems": len(systems), "prior_signatures": len(keys)}
    for cohort, spec in specs.items():
        file = folder / "data" / f"{cohort}.jsonl.gz"
        require(raw(file) == STREAM[cohort], f"catalog {cohort}")
        fingerprint = digest([spec, pins])
        pool = list(records(file))
        require(len(pool) == spec["count"], cohort)
        seed = spec["start"]
        skipped = []
        for i, row in enumerate(pool):
            name = f"{cohort}-{i:05d}"
            require(row["id"] == name and row["config"] == fingerprint, f"record order {name}")
            require(
                all(row[k] == v for k, v in spec.items() if k not in ("count", "start")),
                f"settings {name}",
            )
            require(row["search"]["matched"] == 1 and 1 <= row["search"]["banks"] <= 128, name)
            require(seed <= row["seed"] < spec["start"] + 100000, f"seed order {name}")
            while seed < row["seed"]:
                skipped.append(rejected(cohort, spec, seed, systems, keys))
                seed += 1
            physical(row, cohort)
            if regenerate:
                fam, stats = generate_at(spec, seed)
                require(
                    encode(fam.as_dict()) == encode(row["family"]) and row["search"] == stats,
                    f"generated apparatus {name}",
                )
            ident, hashes = fingerprints(row)
            require(ident not in systems and keys.isdisjoint(hashes), f"overlap at {name}")
            systems.add(ident)
            keys.update(hashes)
            seed += 1
        pools[cohort] = pool
        summary[cohort] = {
            "first": spec["start"],
            "last": seed - 1,
            "systems": len(pool),
            "skipped": skipped,
        }
        pins.append((file.name, raw(file)))
    return pools, digests, summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/incidence")
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(catalogs(args.folder, regenerate=args.regenerate)[2], sort_keys=True, indent=2)
    )
