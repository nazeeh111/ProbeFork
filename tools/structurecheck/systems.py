"""Recover trials from the two native device banks, with separate screens and prices."""

import json
from collections import defaultdict
from itertools import combinations
from random import Random

import numpy as np

from tools.placementcheck.data import DEFAULT, earlier, read, register, specifications
from tools.placementcheck.physical import validate
from tools.placementcheck.sampler import FULL, blocks, menus, replay
from tools.unknowncheck.inputs import canonical
from tools.unknowncheck.physical import chip, distance, inspect, raw_words, system

from . import POPULATIONS, ROOT, digest, equal, fingerprint, logical, require

OPTICS = {"domain": "optics", "mode": "train"}
PRIOR = "035cc493b6cd6d8dcf4f6d09906ba60383ba89ffd9b0e6359fa107228694e184"


def exclusions(temperature):
    devices, cuts = earlier(DEFAULT)  # Regenerate 41 older catalogs' two signature sets.
    files = {"through_unknown": digest(DEFAULT / "data/receipt.json")}
    cohorts = json.loads((ROOT / "experiments/temperature/cohorts.json").read_bytes())
    require(len(cohorts) == len(specifications()) == 6, "exclusion roster")
    for path, specs, key in (
        (DEFAULT / "data", specifications(), "placement"),
        (temperature / "data", cohorts, "family"),
    ):
        for name, spec in specs.items():
            rows = read(path / (name + ".jsonl.gz"))
            require(len(rows) == spec["count"], "short prior catalog", name)
            files[f"{key}/{name}"] = logical(rows)
            for row in rows:
                rebuilt = {
                    k: distance(raw_words(16, values), len(values))
                    for k, values in row["columns"].items()
                }
                require(rebuilt == row["invariants"], "prior menu fingerprint")
                require(system(row[key]["base"]) == row["system"], "prior apparatus fingerprint")
                require(register(row, devices, cuts), "prior overlap", row["id"])
    require(logical(files) == PRIOR, "prior catalog inputs changed")
    prior = {"files": files, "catalogs": 53, "devices": len(devices), "menus": len(cuts)}
    return devices, cuts, prior


def training_candidate(base, extras, rng):
    """Find a matched upgrade without using a planning criterion."""
    groups = defaultdict(list)
    for c in extras:
        if c.bit_count() >= 2:
            groups[c.bit_count()].append(c)
    pairs = [
        (x, y)
        for group in groups.values()
        for x, y in combinations(group, 2)
        if 4 <= (x ^ y).bit_count() <= 12
    ]
    rng.shuffle(pairs)
    for x, y in pairs[:256]:

        def imbalance(u, x=x, y=y):
            return (u & x).bit_count() - (u & y).bit_count()

        def compatible(parts, changed=x ^ y, difference=imbalance):
            return all((u & changed) in (0, u) for u in parts) and any(map(difference, parts))

        pool = [c for c in base if not imbalance(c)]
        if len(pool) < 6:
            continue
        partition = blocks(pool)
        if not compatible(partition):
            continue
        if not any(0 < u & x < u for u in partition):
            # Keep one pair together that both proposed upgrades can separate.
            pairs_to_keep = [
                (1 << i) | (1 << j)
                for plus, minus in ((x & y, FULL & ~(x | y)), (x & ~y, y & ~x))
                for i in range(16)
                if plus >> i & 1
                for j in range(16)
                if minus >> j & 1
            ]
            rng.shuffle(pairs_to_keep)
            for pair in pairs_to_keep:
                restricted = [v for v in pool if v & pair in (0, pair)]
                if len(restricted) >= 6:
                    pool = restricted
                    break
            else:
                continue
        for _ in range(3):
            selected = rng.sample(pool, 6)
            parts = blocks(selected)
            if not compatible(parts) or not any(0 < u & x < u for u in parts):
                continue
            if all((u & x).bit_count() == (u & ~y).bit_count() for u in parts):
                continue
            strata = defaultdict(int)
            for cell in blocks([*selected, x]):
                strata[cell.bit_count()] |= cell
            if any(imbalance(s & c) for s in strata.values() for c in [FULL, *selected]):
                continue
            valid = [
                c
                for c in groups[x.bit_count()]
                if c not in selected and all(u & c in (0, u) for u in parts)
            ]
            if valid:
                return selected, x, y, rng.choice(valid)
    return None


def circuit_trial(seed):
    from probefork.domains import circuit

    rng = Random(seed)
    for attempt in range(1, 129):
        bank = circuit.bank(rng, 16, "train")
        if not bank:
            continue
        base, extras = menus(bank)
        match = training_candidate(base, extras, rng) if len(base) >= 6 else None
        if match is None:
            continue
        selected, x, y, control = match
        if rng.randrange(2):
            x, y = y, x
        panel = {k: bank[k] for k in ("domain", "hypotheses", "apparatus")}
        panel["probes"] = [base[v][0] for v in selected]
        panel["invert"] = [rng.randrange(2) for _ in range(6)]
        slot, polarity = rng.randrange(7), rng.randrange(2)
        arms = {
            k: [extras[v][0], extras[v][1] ^ polarity]
            for k, v in zip(("left", "right", "control"), (x, y, control), strict=True)
        }
        family = {"base": panel, "arms": arms, "slot": slot}
        joint = dict(
            panel,
            probes=panel["probes"] + [p for p, _ in arms.values()],
            invert=panel["invert"] + [v for _, v in arms.values()],
        )
        columns = expanded_columns(chip(joint), slot, arms)
        signatures = {k: distance(raw_words(16, v), len(v)) for k, v in columns.items()}
        return {
            "domain": "circuit",
            "mode": "train",
            "kind": "paired",
            "seed": seed,
            "m": 6,
            "n": 16,
            "budget": 3,
            "family": family,
            "system": system(panel),
            "columns": columns,
            "invariants": signatures,
            "search": {"banks": attempt, "matched": 1},
        }
    return None


def expanded_columns(words, slot, additions):
    """Transpose raw measured words, keeping the declared position of the extra test."""
    values = [
        sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(6 + len(additions))
    ]
    base = values[:6]
    out = {"base": base}
    for key, v in zip(additions, values[6:], strict=True):
        out[key] = [*base[:slot], v, *base[slot:]]
    return out


def circuit_stream(rows, devices, cuts, start=145000000):
    stream, rejected = [], {"unmatched": [], "collision": []}
    for seed in range(start, start + 1_000_000):
        candidate = circuit_trial(seed)
        if candidate is None:
            rejected["unmatched"].append(seed)
        elif not register(candidate, devices, cuts):
            rejected["collision"].append(seed)
        else:
            index = len(stream)
            row = rows[index]
            candidate.update(id=f"train-{index:05d}")
            require(canonical(row) == canonical(candidate), "circuit stream", seed, index)
            inspect(row)
            stream.append([candidate["columns"][k] for k in ("left", "right")])
            if len(stream) % 128 == 0:
                print("Checked", len(stream), "circuits", flush=True)
            if len(stream) == len(rows):
                return np.array(stream, dtype=np.int64), rejected
    raise ValueError("circuit seed allocation exhausted")


def controls(original):
    n = len(original)
    require(original.shape == (n, 2, 7), "circuit dimensions")
    order = np.random.default_rng(261410).permuted(
        np.broadcast_to(np.arange(16), (n, 1, 7, 16)), axis=-1
    )
    shuffled = ((original[..., None] >> order) & 1) @ (1 << np.arange(16))
    for x, y in (
        (original, shuffled),
        (original[:, 0] & original[:, 1], shuffled[:, 0] & shuffled[:, 1]),
    ):
        equal(np.bitwise_count(x), np.bitwise_count(y), "contingencies")

    rng = np.random.default_rng(261411)
    iid = rng.integers(65536, size=(n, 1, 7), dtype=np.int64).repeat(2, axis=1)
    replaced = rng.integers(7, size=n, dtype=np.int64)
    pending = np.arange(n)
    while pending.size:
        labels = replaced[pending]
        draw = rng.integers(65536, size=len(pending), dtype=np.int64)
        iid[pending, 1, labels] = draw
        pending = pending[draw == iid[pending, 0, labels]]
    require(np.all((iid[:, 0] != iid[:, 1]).sum(axis=1) == 1), "IID replacements")
    fixed = np.stack([original[:, 0], original[:, 0]], axis=1)
    return {"circuit": original, "shuffle": shuffled, "iid": iid, "fixed": fixed}


def placement_stream(rows, ledger, devices, cuts, start=146000000):
    require(0 < len(ledger) <= 1_000_000, "ledger length")
    columns, collisions = [], []
    for i, entry in enumerate(ledger):
        seed = start + i
        gaps, raw = replay(seed, OPTICS)
        if raw is None:
            tag = "no-qualifying-pair"
        elif not register(raw, devices, cuts):
            tag = "collision"
            collisions.append([seed, logical(raw)])
        else:
            index = len(columns) // 2
            require(index < len(rows), "excess accepted placement")
            tag = f"aperture-{index:05d}"
            row = rows[index]
            require(
                canonical(row) == canonical(dict(raw, id=tag, seed=seed)),
                "placement or forced prices",
                seed,
            )
            _, measured = validate(row, OPTICS)
            tables = expanded_columns(
                measured, row["placement"]["slot"], ("x", "y", "z", "control")
            )
            require(tables == row["columns"], "measured optical tables")
            columns.extend([[tables["x"], tables[a]] for a in ("y", "z")])
        require(canonical(entry) == canonical([seed, gaps, tag]), "ledger mismatch", seed)
        if (i + 1) % 128 == 0:
            print("Checked", i + 1, "aperture banks and", len(columns) // 2, "pairs", flush=True)
    require(len(columns) == 2 * len(rows) and ledger[-1][-1] == rows[-1]["id"], "last bank")
    return np.array(columns, dtype=np.int64), collisions


def reconstruct(data, temperature):
    devices, cuts, prior = exclusions(temperature)
    print("Reconstructed prior exclusions.", flush=True)
    training = read(data / "train.jsonl.gz")
    tests = read(data / "aperture.jsonl.gz")
    ledger = read(data / "ledger.jsonl.gz")
    require(len(training) == 1024 and len(tests) == 320, "catalog sizes")
    original, rejected = circuit_stream(training, devices, cuts)
    pools = controls(original)
    with np.load(data / "inputs.npz", allow_pickle=False) as saved:
        require(sorted(saved.files) == sorted(POPULATIONS), "input pool roster")
        for key, tables in pools.items():
            observed = saved[key]
            require(observed.dtype == np.int64, "input dtype", key)
            equal(observed, tables, "control", key)
    control_cuts = {
        distance(raw_words(16, table.tolist()), 7)
        for tables in pools.values()
        for table in tables.reshape(-1, 7)
    }
    cuts.update(control_cuts)
    columns, collisions = placement_stream(tests, ledger, devices, cuts)
    report = {
        "prior": prior,
        "train": logical(training),
        "aperture": logical(tests),
        "ledger": logical(ledger),
        "banks": len(ledger),
        "feasible": sum(len(v) for _, v, _ in ledger),
        "training_skips": rejected,
        "aperture_collisions": collisions,
        "training_bits": 16 * 9 * len(training),
        "optical_bits": 16 * 10 * len(tests),
        "controls": fingerprint(pools),
        "pool_invariants": len(control_cuts),
    }
    return columns, report
