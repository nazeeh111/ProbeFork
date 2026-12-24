"""Reconstruct the optical panels and check all previous exclusion fingerprints.

Python standard library only. This verifier does not run the catalog generator
or simulator. Input columns are regenerated from the explicit apertures.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "results/correspondence"
RECEIPT = "e7926b8112c8d78a44eb97107242d54bab35e33d2869c41edf1e94695170c8f8"
PROTOCOL = "512c4521e805fdc0d73e8c1f7894b3de3adbf5ac23625e8423d5c35167803a50"
PANELS = "6d82d6aeab62ca3941294e4d0ab90f6e11d9e7694e6cc71ae1abd6020c013125"
DESIGNS = {
    "aperture": (
        320,
        71000000,
        "train",
        "b8cf24daba59345dfb177dfd2659893458d0f691f05312165b5789e275097ec7",
    ),
    "signed": (
        128,
        72000000,
        "mechanism",
        "4980ddae391a49210a2350d4a8aee1924b3f0ca3ea7dbfd5a23576b34ff9a43b",
    ),
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def raw(path):
    return sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def records(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def words(columns, n=16):
    return [sum(((c >> j) & 1) << i for i, c in enumerate(columns)) for j in range(n)]


def fingerprints(row):
    """Recompute every Hamming-distance invariant, including old controls."""
    designs = row["contexts"].values() if "contexts" in row else (row,)
    tables = []
    for d in designs:
        base = d["family"]["base"] if "family" in d else d["panel"]
        identity = digest([base["apparatus"], sorted(base["hypotheses"], key=encode)])
        check(identity == row["system"], "system signature")
        result = {}
        for role, cols in d["columns"].items():
            values = words(cols, row["n"])
            distances = sorted(sorted((a ^ b).bit_count() for a in values) for b in values)
            result[role] = digest([len(cols), distances])
        check(result == d["invariants"], "prediction fingerprint")
        tables.extend(result.values())
    return row["system"], tables


def partition(cols):
    groups = defaultdict(list)
    for i, x in enumerate(words(cols)):
        groups[x].append(i)
    return frozenset(tuple(v) for v in groups.values())


def optics(row, signed):
    """Sum exact fourth roots of unity with the signed mask amplitudes."""
    family = row["family"]
    unit = family["base"]
    check(
        unit["domain"] == "optics" and unit["apparatus"] == {"period": 4, "radius": 2},
        "optical geometry",
    )
    plates = [h["sites"] for h in unit["hypotheses"]]
    check(
        len({tuple(sorted(map(tuple, p))) for p in plates}) == len(plates) == 16, "duplicate masks"
    )
    count = len(plates[0])
    negatives = sum(w < 0 for _, _, w in plates[0])
    check(count in (6, 7, 8) and negatives in ((1, 2) if signed else (0,)), "mask family")
    for sites in plates:
        check(len(sites) == len({(x, y) for x, y, w in sites}) == count, "open site count")
        check(
            all(abs(x) <= 2 and abs(y) <= 2 and w in (-1, 1) for x, y, w in sites)
            and sum(w < 0 for x, y, w in sites) == negatives,
            "phase plate",
        )

    def detector(item, reference):
        definition, reverse = item
        u, v = definition["u"], definition["v"]
        a, b = definition["ref"]
        check(reverse in (0, 1) and 0 <= u < 4 and 0 <= v < 4 and (u or v), "detector pixel")
        check(a * b == 0 and abs(a + b) in ((1, 2, 3) if reference else (0,)), "reference phase")
        real, imag = (1, 0, -1, 0), (0, -1, 0, 1)
        col = 0
        for j, sites in enumerate(plates):
            values = [((u * x + v * y) % 4, w) for x, y, w in sites]
            re = a + sum(real[k] * w for k, w in values)
            im = b + sum(imag[k] * w for k, w in values)
            col += ((re**2 + im**2 > definition["cut"]) ^ reverse) << j
        return col

    older = [detector(x, False) for x in zip(unit["probes"], unit["invert"], strict=True)]
    slot = family["slot"]
    check(len(older) == 6 and slot in range(7), "old probes")
    expected = {"base": older}
    extra = {}
    for role in ("left", "right", "control"):
        c = detector(family["arms"][role], True)
        extra[role] = c
        columns = older[:slot] + [c] + older[slot:]
        check(
            len({min(x, 65535 - x) for x in columns}) == 7 and all(0 < x < 65535 for x in columns),
            "duplicate or constant detector",
        )
        expected[role] = columns
    check(expected == row["columns"], "physical predictions")
    before = partition(older)
    refined = partition(expected["left"])
    check(
        partition(expected["control"]) == before
        and refined != before
        and partition(expected["right"]) == refined,
        "candidate classes",
    )
    x, y, z = [extra[k] for k in ("left", "right", "control")]
    check(
        x.bit_count() == y.bit_count() == z.bit_count() and x not in (y, 65535 ^ y),
        "one-test counts",
    )
    for v in (y, 65535 ^ y):
        check(
            any(
                sum(x >> i & 1 for i in block) != sum(v >> i & 1 for i in block) for block in before
            ),
            "exchange within old classes",
        )
    sizes = {i: len(block) for block in refined for i in block}
    for c in older:

        def contingency(probe, base=c):
            return Counter((sizes[i], base >> i & 1, probe >> i & 1) for i in range(16))

        check(contingency(x) == contingency(y), "stratified contingency table")
    return 16 * sum(len(v) for v in expected.values())


def manifest(folder):
    check(raw(folder / "cohorts.json") == RECEIPT, "cohort manifest")
    plan = ROOT / "experiments/correspondence"
    check(
        raw(plan / "PROTOCOL.md") == PROTOCOL and raw(plan / "panels.json") == PANELS, "study plan"
    )
    info = json.loads((folder / "cohorts.json").read_bytes())
    check(info["protocol"] == PROTOCOL and set(info["panels"]) == set(DESIGNS), "protocol")
    return info


def read_cohort(folder, name):
    path = folder / "data" / f"{name}.jsonl.gz"
    meta = manifest(folder)["panels"][name]
    check(raw(path) == meta["archive"], "changed optical archive")
    rows = list(records(path))
    count, start, mode, config = DESIGNS[name]
    check(len(rows) == count == meta["rows"], "panel count")
    spec = {
        "domain": "optics",
        "kind": "paired",
        "n": 16,
        "m": 6,
        "budget": 3,
        "mode": mode,
        "config": config,
    }
    stream = sha256()
    for i, row in enumerate(rows):
        check(all(row[k] == v for k, v in spec.items()), "cohort identity")
        check(
            row["id"] == f"{name}-{i:05d}" and row["seed"] == start + i,
            "missing or misordered system",
        )
        stream.update(encode(row) + b"\n")
    check(
        meta["data"] == stream.hexdigest() and meta["last"] == rows[-1]["seed"],
        "uncompressed fingerprint",
    )
    return rows


def audit(folder):
    info = manifest(folder)
    prior = info["inputs"]
    systems, keys = set(), set()
    old = old_keys = 0
    check(
        len(prior) == 24
        and digest(prior) == "f3dfe4d14f764a2174d9be5393e364f50b6cbfbe74852f754fa583e7b4061d15",
        "prior populations",
    )
    for path, pin in prior.items():
        check(raw(ROOT / path) == pin, "changed exclusion input")
        for row in records(ROOT / path):
            identity, signatures = fingerprints(row)
            old += 1
            old_keys += len(signatures)
            systems.add(identity)
            keys.update(signatures)
    check(old == info["earlier"] == 10128, "prior population count")
    stats = {
        "cohort_manifest": RECEIPT,
        "archives": len(prior),
        "old_records": old,
        "old_tables": old_keys,
        "old_distinct_systems": len(systems),
        "old_distinct_fingerprints": len(keys),
    }
    for name in DESIGNS:
        rows = read_cohort(folder, name)
        bits = 0
        for row in rows:
            identity, signatures = fingerprints(row)
            check(
                identity not in systems and not keys.intersection(signatures), "population overlap"
            )
            bits += optics(row, name == "signed")
            systems.add(identity)
            keys.update(signatures)
        check(info["panels"][name]["bits"] == bits, "wrong prediction count")
        stats[name] = {
            "rows": len(rows),
            "tables": 4 * len(rows),
            "physical_bits": bits,
            "last_seed": rows[-1]["seed"],
            "archive": info["panels"][name]["archive"],
        }
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    print(json.dumps(audit(p.parse_args().folder), indent=2))
