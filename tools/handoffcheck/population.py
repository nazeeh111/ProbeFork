"""Check the protocol, all exclusions and the actual candidate libraries."""

import json
from hashlib import sha256
from itertools import chain

from tools.pairaudit.cohorts import digest, encode, fingerprints, optics, partition, raw, records

from . import FULL, ROOT, SEEDS, require

PINS = {
    "handoff/PROTOCOL.md": "d9a078a5461e18c76e048410c4e1729dec8791f66c5cbfddd5036903ed165bea",
    "handoff/cohorts.json": "d456e36ca8123b87a0410895b4e78ff43b5001fd70b05339dcd9b8c480adaf8a",
    "run.json": "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99",
    "catalog.py": "2760948746c1f435842b97cffb5f1c27a788f4b5d62176bfee50fac58dc3e1e8",
    "stats.py": "3958e29e8685e96ee14fc8de99dc8d602859b0cc420f2ffaa561a30d11956901",
    "kernels.cpp": "27c8772e58947fbca1cfee57f9bcd076c9b138d73e429662e50e3f79bea7f455",
    "lookahead.py": "d9c9282ad34865d8ef5df5ee795f0af318ca253b26b3f7806d75313c65208527",
    "strict/evaluate.py": "ae4856307196f45a5db4bc2338e69721caa6228f57d15c666134fc4467e716eb",
}
PRIOR = "27c44983afdb2a353facd98c5dc7025b9f3ccb4c0ac52dbfc0ffaf2ad5ecfb81"
STREAMS = {
    "aperture": "823992300675df49c3f07633d1eaa0730e512d8b6c14d44c110392dc92c44cd8",
    "phase": "58f3fd0b900c2edb39c82b2ac3d4629d4d62d858a7c0b834685a6ec015139a8f",
    "adder": "5de559bc7dfa207f95b80fedb3e356630518d8479e2329518b27c4b8292c65b7",
}
# Bit v of input i is the value of that input on stimulus v.
INPUT = [sum(((v >> i) & 1) << v for v in range(1024)) for i in range(10)]


def adder(row):
    """Evaluate each netlist for all 1,024 inputs, with and without each fault."""
    family = row["family"]
    p = family["base"]
    chip, cases = p["apparatus"], p["hypotheses"]
    gates = chip["gates"]
    require(
        p["domain"] == "circuit"
        and chip["inputs"] == 10
        and len(gates) == 27
        and chip["out"] == 36
        and len(cases) == 16,
        "adder shape",
    )
    # Input ordering is specified by the propagate gates of the five stages.
    pins = list(chain.from_iterable(gates[j][1:] for j in (0, 2, 7, 12, 17)))
    require(sorted(pins) == list(range(10)), "adder input pairs")
    operands = [
        [sum(((v >> i) & 1) << j for j, i in enumerate(pins[b::2])) for v in range(1024)]
        for b in (0, 1)
    ]
    target = sum(
        ((a + b).bit_count() & 1) << v for v, (a, b) in enumerate(zip(*operands, strict=True))
    )
    outputs, states = set(), []
    for fault in [None, *cases]:
        x = INPUT.copy()
        if fault is not None:
            require(
                set(fault) == {"site", "stuck"}
                and 10 <= fault["site"] <= 36
                and fault["stuck"] in (0, 1),
                "invalid stuck fault",
            )
        for i, (op, a, b) in enumerate(gates, 10):
            require(0 <= a < i and 0 <= b < i, "noncausal circuit")
            bit = {"or": x[a] | x[b], "and": x[a] & x[b], "xor": x[a] ^ x[b]}[op]
            if fault is not None and fault["site"] == i:
                bit = ((1 << 1024) - 1) * fault["stuck"]
            x.append(bit)
        if fault is None:
            require(x[-1] == target, "wrong fault-free parity function")
        else:
            require(
                x[-1] not in outputs and 64 <= x[-1].bit_count() <= 960,
                "duplicate or inadmissible fault function",
            )
            states.append(x)
        outputs.add(x[-1])

    def read(probe, reverse, extra=False):
        i, v = probe["wire"], probe["vector"]
        require(
            (10 <= i < 36 if extra else i == 36) and 0 <= v < 1024 and reverse in (0, 1),
            "invalid tap, vector or polarity",
        )
        return sum((((x[i] >> v) & 1) ^ reverse) << j for j, x in enumerate(states))

    base = [read(q, b) for q, b in zip(p["probes"], p["invert"], strict=True)]
    require(base == row["columns"]["base"], "output prediction")
    for arm, (q, b) in family["arms"].items():
        columns = base.copy()
        columns.insert(family["slot"], read(q, b, extra=True))
        require(columns == row["columns"][arm], "internal prediction")


def physical(row, cohort):
    f, c = row["family"], row["columns"]
    require(
        set(f["arms"]) == {"left", "right", "control"}
        and set(c) == {"base", *f["arms"]}
        and len(c["base"]) == 6
        and f["slot"] in range(7),
        "intervention shape",
    )
    if cohort == "adder":
        adder(row)
    else:
        optics(row, signed=cohort == "phase")
    for cols in c.values():
        cuts = {min(v, v ^ FULL) for v in cols}
        require(0 not in cuts and len(cuts) == len(cols), "duplicate or constant")
    old, new = partition(c["base"]), partition(c["left"])
    require(
        old == partition(c["control"]) and new == partition(c["right"]) and old != new,
        "incorrect resolution match",
    )
    x, y, z = [c[a][f["slot"]] for a in ("left", "right", "control")]
    require(
        x.bit_count() == y.bit_count() == z.bit_count() and x not in (y, FULL ^ y),
        "mismatched marginals",
    )
    for mask in {sum(1 << i for g in new if len(g) == k for i in g) for k in map(len, new)}:
        for probe in [FULL, *c["base"]]:
            require(
                (probe & mask & x).bit_count() == (probe & mask & y).bit_count(),
                "stratified pairwise mismatch",
            )
    for v in (y, FULL ^ y):
        require(
            any(sum((x >> i) & 1 for i in g) != sum((v >> i) & 1 for i in g) for g in old),
            "exchangeable within old classes",
        )


def prior():
    """Recompute the apparatus and Hamming-distance keys even for unscored controls."""
    files = sorted((ROOT / "results/datasets").glob("*.jsonl.gz"))
    pins = [(p.name, raw(p)) for p in files]
    require(digest(pins) == PRIOR, "changed set of prior catalogs")
    systems, tables = set(), set()
    for path in files:
        for row in records(path):
            system, keys = fingerprints(row)
            systems.add(system)
            tables.update(keys)
    require(len(systems) == 8208 and len(tables) == 22225, "prior population")
    return pins, systems, tables


def load(folder, regenerate=False):
    plan = ROOT / "experiments"
    for label, pin in PINS.items():
        require(raw(plan / label) == pin, f"changed design input {label}")
    require(tuple(json.loads((plan / "run.json").read_bytes())["seeds"]) == SEEDS, "seed order")
    designs = json.loads((plan / "handoff/cohorts.json").read_bytes())
    pins, systems, tables = prior()
    pools, summary = {}, {}
    for cohort, spec in designs.items():
        path = folder / "data" / f"{cohort}.jsonl.gz"
        config = digest([spec, pins])
        pool = list(records(path))
        require(len(pool) == spec["count"], f"incomplete {cohort}")
        observed = sha256()
        for i, row in enumerate(pool):
            # There were no rejected seeds in these three released streams.
            label = f"{cohort}-{i:05d}"
            require(
                row["id"] == label and row["seed"] == spec["start"] + i and row["config"] == config,
                f"selection or exclusions at {label}",
            )
            require(
                all(row[k] == spec[k] for k in ("n", "m", "budget", "kind", "mode", "domain"))
                and row["search"]["matched"] == 1
                and 1 <= row["search"]["banks"] <= 128,
                f"sampling parameters at {label}",
            )
            physical(row, cohort)
            if regenerate:
                from probefork.generate import generate

                stats = {}
                actual = generate(
                    spec["start"] + i,
                    domain=spec["domain"],
                    mode=spec["mode"],
                    m=6,
                    n=16,
                    stats=stats,
                )
                require(
                    encode(actual.as_dict()) == encode(row["family"]) and stats == row["search"],
                    f"seed regeneration at {label}",
                )
            system, keys = fingerprints(row)
            require(system not in systems and tables.isdisjoint(keys), f"overlap at {label}")
            systems.add(system)
            tables.update(keys)
            observed.update(encode(row) + b"\n")
        require(observed.hexdigest() == STREAMS[cohort], f"changed stream {cohort}")
        pools[cohort] = pool
        pins.append((path.name, raw(path)))
        summary[cohort] = {
            "systems": len(pool),
            "first": pool[0]["seed"],
            "last": pool[-1]["seed"],
            "records_sha256": observed.hexdigest(),
        }
    return pools, summary
