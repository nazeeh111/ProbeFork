"""Verify a frozen release before interpreting or regenerating any result."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json

from .devices import DESIGNS, PEER, HERE, device, require, source
from .systems import COUNTS, ROLES, REGISTRATION, cases, original_hashes, panel, invariant


def inventory(folder):
    return {
        p.relative_to(folder).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def check_inventory(folder):
    expected = json.loads((HERE / "sha256.json").read_text())
    found = inventory(folder)
    for key in expected.keys() | found.keys():
        require(found.get(key) == expected.get(key), f"different or missing file {key}")
    require(
        sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() == REGISTRATION,
        "study protocol changed",
    )
    for doc, value in (
        ("FRONTIER.md", "d2d994f72ee6aecf4b1678bac4b92a53b5e555b3d3fa332763cf89b63ee83865"),
        ("EXPANSION.md", "ec85417d9fe16252db3465408a475a597a50840b85ff56cbc053416ec17bd639"),
        ("SHIFT.md", "6848797f9e1674a5de124f37947afcdfdc6bf2d5091284733fec3a804393098f"),
        ("GUARD.md", "4ade1feb58febdd22731d10b88256dad0b1fcb437b59eac05a664df2f000d688"),
    ):
        require(
            sha256((HERE / doc).read_bytes()).hexdigest() == value, "changed analysis note " + doc
        )
    for name in DESIGNS:
        source(name)
    require(
        sha256((HERE / "rtl/LICENSE.md").read_bytes()).hexdigest()
        == "035eff801c287c83a493092c1aa9445efa4bb53ed48b06af47fe3dac66896ca8",
        "original license changed",
    )
    print(len(found), "evidence files, study notes and all HDL source digests verified", flush=True)


def verify_cases(folder):
    blocked, previous = original_hashes()
    require(
        json.loads((folder / "sampling.json").read_text())
        == dict(archives=previous, protocol=REGISTRATION),
        "wrong exclusion set",
    )
    identities = set()
    counts = Counter()
    last = {}
    net = {name: device(name) for name in DESIGNS}
    meta = {n: json.loads((folder / f"{n}.json").read_text()) for n in DESIGNS}
    for row in cases(folder):
        n, kind = row["design"], row["regime"]
        key = (n, kind)
        start = 62_000_000 + DESIGNS.index(n) * 100_000 + int(kind == "parity") * 50_000
        require(last.get(key, start - 1) < row["seed"] < start + 4096, "bad sample seed")
        last[key] = row["seed"]
        require(row["id"] == f"{n}-{kind}-{counts[key]:03d}", "missing cohort record")
        counts[key] += 1
        g = row["groups"]
        ids = (n, *sorted(g))
        require(
            len(g) == len(set(g)) == 16 and 0 in g and ids not in identities,
            "non-distinct or repeated fault library",
        )
        identities.add(ids)
        for i, f in zip(g, row["faults"], strict=True):
            require(f in meta[n]["classes"][i]["aliases"], "wrong fault representative")
            require((i == 0) == (f["signal"] == "healthy"), "wrong nominal label")
        patterns = {invariant(t) for t in row["columns"].values()}
        require(not (patterns & blocked), "reused panel invariant")
        blocked.update(patterns)
        if kind == "parity":
            changed = [
                row["measurements"][role][row["slot"]] for role in (*ROLES["parity"], "control")
            ]
            require(
                len(set(x[0] for x in changed)) == 1 and len(set(x[1] for x in changed)) == 3,
                "expected one mask and three distinct stimuli",
            )
        else:
            require(
                all(mask.bit_count() == 1 for mask, v, inv in row["measurements"]["ordinary"]),
                "parity measurement in single-pin set",
            )
        require(
            ("peer" in row) == (n in PEER) and ("capability" in row) == (n in PEER),
            "unknown or missing comparison",
        )
        panel(row, net[n])
    for n in DESIGNS:
        for regime, k in COUNTS.items():
            require(
                counts[n, regime] == k and meta[n]["counts"][regime]["accepted"] == k,
                "incomplete design",
            )
    print(
        len(identities), "source cases, partitions, labels and response tables checked", flush=True
    )


def check(folder):
    from .certify import compute
    from .defer import run as defer
    from .equations import run as equations
    from .example import verify_trace
    from .risk import run as risk
    from .instruments import run as instruments
    from .shift import run as shift
    from .coverage import run as coverage
    from .guard import run as guard
    from .icarus import run
    from .readout import run as readout
    from .tables import summarize
    from .sweep import run as sweep
    from .expanded import run as expanded

    check_inventory(folder)
    check_inputs(folder)
    verify_cases(folder)
    run(folder)
    equations(folder)
    readout(folder)
    compute(folder)
    defer(folder)
    summarize(folder)
    verify_trace(folder)
    risk(folder)
    guard(folder)
    sweep(folder)
    instruments(folder)
    shift(folder)
    coverage(folder)
    expanded(folder)


def check_inputs(folder):
    """Bind the ten trajectory batches to the original models, also without Torch."""
    from .tables import SEEDS

    top = HERE.parents[1]
    ledger = json.loads((top / "results/audit/provenance/ledger.json").read_text())
    weights = json.loads((folder / "checkpoints.json").read_text())
    layout = json.loads((folder / "batching.json").read_text())
    require(weights.pop("protocol") == layout.pop("protocol") == REGISTRATION, "wrong scoring plan")
    expected = {
        f"weights/{model}-{s}.safetensors"
        for model in ("smol", "smol_standard", "smol_summary", "smol_ordinary", "grid")
        for s in SEEDS
    }
    require(set(weights) == expected, "unknown checkpoint")
    for name, digest in weights.items():
        current = sha256((top / "results" / name).read_bytes()).hexdigest()
        require(
            layout.pop(name) == ledger["inputs"][name] == current == digest,
            "different trained weights",
        )
    total = 0
    for name in DESIGNS:
        for b in (3, 4):
            checks = layout.pop(f"{name}-{b}")
            n = checks.pop("trajectories")
            require(
                n == 72 * 16 * 128
                and all(x == 0 for x in checks.values())
                and set(checks) == {"count_changes", "delta", "outcomes", "paths", "root_changes"},
                "unexpected layout comparison",
            )
            total += n
    require(not layout, "unrecognized inference comparison")
    print(
        len(weights), "trained checkpoints,", total, "direct paths with equal actions", flush=True
    )


def compare(folder):
    """Compare a separate re-creation while ignoring archive metadata and solver banners."""
    import gzip
    import numpy as np
    from .equations import run as equations
    from .systems import RESULTS
    from .tables import read_archive

    require(folder.resolve() != RESULTS.resolve(), "specify a separate regenerated folder")
    check_inventory(RESULTS)
    expected = inventory(RESULTS)
    current = inventory(folder)
    require(current.keys() == expected.keys(), "different evidence file inventory")
    equations(folder)
    for name, value in current.items():
        if value == expected[name] or name.endswith(".log.gz"):
            continue
        a, b = folder / name, RESULTS / name
        if name == "equations.json":

            def content(path):
                info = json.loads(path.read_text())
                for module in info.values():
                    for label in ("equivalence", "mutant"):
                        del module[label]["log"]
                return info

            same = content(a) == content(b)
        elif name.endswith(".gz"):
            same = gzip.decompress(a.read_bytes()) == gzip.decompress(b.read_bytes())
        elif name.endswith(".npz"):
            x, y = read_archive(a), read_archive(b)
            same = x.keys() == y.keys() and all(
                x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in x
            )
        else:
            same = False
        require(same, f"changed result in {name}")
    print(len(current), "regenerated evidence files agree on content", flush=True)
