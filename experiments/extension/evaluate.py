"""Apply the predeclared change to one unidentified direction, with no refitting."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from experiments import catalog
from experiments.merge import load, write_npz
from experiments.placement.generate import verify
from experiments.placement.train import examples
from experiments.structure.data import METHODS, SEEDS
from experiments.structure.evaluate import decide, heads
from experiments.structure.train import closure
from experiments.temperature.analyze import table
from experiments.temperature.data import save_json
from probefork import Utility
from .data import DESIGN, HERE, ROOT, SIZE, SOURCE, plan, require, sha

ORDER_SEED = 261421


def extend(model: Utility) -> Utility:
    """Preserve a and b+c, setting the coefficient of world count to zero in s times the logit."""
    offset = model.b+model.c
    return Utility(model.a, -offset, 2*offset)


def check_identity(raw, new):
    """Check the symbolic transformation exactly, then measure the floating-point change."""
    require(new == extend(raw), "extension mismatch")
    a, b, c = map(Fraction, (raw.a, raw.b, raw.c))
    eta = b+c
    discrepancy = []
    for n in range(1, 17):
        s = 2*n
        source = a/s+2*b*n/s+c
        projected = a/s-2*eta*n/s+2*eta
        require(source == projected == a/s+eta, "changed fixed preactivation")
        for worlds in range(n, 2*n+1):
            require(a-2*eta*(worlds-n)+2*eta*worlds == a+2*eta*n, "numerator")
        discrepancy.append(abs(raw(s, n)-new(s, n)))
    # This test concerns the actual deployed binary64 sum, represented exactly.
    numerator = Fraction(new.a)
    beta = Fraction(new.c)
    expected = numerator+beta > 0 and numerator+2*beta <= 0
    require(new.sign.limit() == (None if expected else 0), "unexpected setting limit")
    return max(discrepancy)


def models():
    original = heads(SOURCE)
    selected = {}
    diagnostics = []
    for method in METHODS:
        for kind in ("fixed", "extended", "circuit"):
            for seed in SEEDS:
                base = f"{method}-fixed-{seed}"
                name = f"{method}-{kind}-{seed}"
                if kind != "extended":
                    selected[name] = original[name]
                    continue
                raw, initial = original[base], original[f"initial-{seed}"]
                policy = extend(raw)
                selected[name] = policy
                trace = load(SOURCE/"training"/(base+".npz"))
                gaps = {key: float(abs(trace[key][1]-trace[key][2])) for key in ("first", "last")}
                diagnostics.append(dict(method=method, seed=seed, **gaps,
                                        drift=abs((raw.b-raw.c)-(initial.b-initial.c)),
                                        max_error=check_identity(raw, policy),
                                        certified=policy.sign.limit() is None))
    for kind in ("initial", "projected"):
        for seed in SEEDS:
            base = original[f"initial-{seed}"]
            if kind == "projected":
                check_identity(base, extend(base))
            selected[f"{kind}-{seed}"] = extend(base) if kind == "projected" else base
    for name in ("hand", "flat"):
        selected[name] = original[name]
    require(len(selected) == 194 and len(diagnostics) == 48, "roster")
    return selected, diagnostics


def devices(folder):
    receipt = json.loads((folder/"receipt.json").read_bytes())
    rows = list(catalog.records(folder/"aperture.jsonl.gz"))
    require(receipt["design"] == DESIGN and receipt["script"] == sha(HERE/"data.py")
            and len(rows) == SIZE and catalog.digest(rows) == receipt["aperture"], "catalog")
    ledger = list(catalog.records(folder/"ledger.jsonl.gz"))
    require(catalog.digest(ledger) == receipt["ledger"], "ledger")
    require([(i, label) for i, _, label in ledger if label.startswith("aperture-")] ==
            [(row["seed"], row["id"]) for row in rows], "selection records")
    for i, row in enumerate(rows):
        require(row["id"] == f"aperture-{i:05d}", "pair order")
        verify(row)
    random = np.random.default_rng(ORDER_SEED)
    order = np.array([random.permutation(7) for row in rows], np.int8).repeat(2, axis=0)
    q = np.asarray([row["forced"] for row in rows], dtype=np.int16)
    require(np.all(q.sum(1).max(1) < q.max(2).sum(1)), "conflict rule")
    return dict(columns=examples(rows), ids=np.asarray([r["id"] for r in rows]),
                priority=order, forced=q)


def sources():
    scripts = (Path(__file__), HERE/"data.py", HERE/"PROTOCOL.md",
               HERE.parent/"structure/evaluate.py", HERE.parent/"refinement/tree.py",
               HERE.parent/"refinement/copies.py", ROOT/"probefork/acquisition.py")
    return {s.relative_to(ROOT).as_posix(): sha(s) for s in scripts}


def run(folder, check=False):
    plan()
    closure(SOURCE, SOURCE/"data")
    fingerprint = sources()
    policies, audit = models()
    pairs = devices(folder/"data")
    archive = decide(pairs, policies, 1)
    path = folder/"deployment.npz"
    require(not check or path.is_file(), "missing decisions")
    write_npz(path, **archive)
    table(folder/"tables/invariance.csv", audit, check)
    require(sources() == fingerprint, "changed source")
    result = dict(protocol=DESIGN, programs=fingerprint, fits=sha(SOURCE/"fitted.json"),
                  catalog=sha(folder/"data/receipt.json"), tie_seed=ORDER_SEED,
                  invariance=sha(folder/"tables/invariance.csv"), archive=sha(path))
    save_json(folder/"evaluation.json", result, check)
    print("Verified", archive["specimen"].size, "trajectories on", SIZE, "pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check)
