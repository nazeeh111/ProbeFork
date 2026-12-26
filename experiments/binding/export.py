"""Export the first Joint seed to a standard-library JSON network."""

import argparse
import json
from pathlib import Path

from experiments.merge import load

from .data import ROOT, PROTOCOL, SEEDS, STEPS, digest, plan, require
from .train import validate_fit

TARGET = ROOT / "probefork/data/binding.json"


def run(folder, check):
    plan()
    seed = SEEDS[0]
    record = validate_fit(folder, seed, "joint", STEPS)
    file = folder / f"fit/joint-{seed}.npz"
    values = load(file)
    require(sum(v.size for v in values.values()) == 540, "parameter count")
    report = dict(format="probefork-binding-v1", seed=seed, mode="joint", source=record["fit"],
                  protocol=PROTOCOL, parameters={k: v.tolist() for k, v in values.items()})
    blob = (json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if not check and not TARGET.exists():
        with TARGET.open("xb") as output:
            output.write(blob)
    require(TARGET.read_bytes() == blob, "export differs from the first fitted Joint seed")
    print(digest(TARGET), "binding.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    run(opts.folder, opts.check)
