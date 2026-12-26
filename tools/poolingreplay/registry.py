"""Read trained arrays only after validating the complete input inventory."""

import json

from tools.bindingreplay.inference import read_model
from tools.bindingreplay.population import SOURCES

from . import FROZEN, MODES, PROTOCOL, SEEDS, digest, native, pin, require


def inventory(folder, *, pilot):
    pin()
    seeds = (233,) if pilot else SEEDS
    design = json.loads((folder / "design.json").read_bytes())
    frozen = {
        "sources": FROZEN,
        "protocol": PROTOCOL,
        "steps": 8 if pilot else 512,
        "pairs": 32,
        "parameters": 540,
        "population": SOURCES[5][1],
        "pilot": pilot,
        "seeds": list(seeds),
    }
    require(
        {k: v for k, v in design.items() if k not in ("torch", "numpy")} == frozen,
        "design does not match the study plan",
    )
    design_hash = digest(folder / "design.json")
    fits = {f"{kind}-{s}" for s in seeds for kind in MODES}
    initial = {f"initial-{s}" for s in seeds}
    for path, suffix, wanted in (
        ("fit", "npz", fits | initial),
        ("training", "npz", fits),
        ("reports", "json", fits),
        ("draws", "npz", {str(s) for s in seeds}),
    ):
        require(
            {f.stem for f in (folder / path).glob("*." + suffix)} == wanted,
            "incomplete or unexpected run",
            path,
        )
    weights = {k + ".npz": digest(folder / f"fit/{k}.npz") for k in sorted(fits | initial)}
    for seed in seeds:
        draw = digest(folder / f"draws/{seed}.npz")
        for mode in MODES:
            stem = f"{mode}-{seed}"
            rec = json.loads((folder / f"reports/{stem}.json").read_bytes())
            require(
                rec["seed"] == seed and rec["mode"] == mode and rec["pool"] == native(mode),
                "fit label",
                stem,
            )
            require(
                rec["design"] == design_hash
                and rec["draws"] == draw
                and rec["trained"] == weights[stem + ".npz"]
                and rec["initial"] == weights[f"initial-{seed}.npz"]
                and rec["training"] == digest(folder / f"training/{stem}.npz"),
                "fit provenance",
                stem,
            )
    return seeds, design_hash, weights


def load(folder, *, pilot):
    seeds, design, weights = inventory(folder, pilot=pilot)
    matrices = {}
    for seed in seeds:
        for mode in ("initial", *MODES):
            parameters, fingerprint = read_model(folder, mode, seed)
            require(fingerprint == weights[f"{mode}-{seed}.npz"], "checkpoint changed")
            matrices[mode, seed] = parameters
    return seeds, matrices, {"design": design, "weights": weights}
