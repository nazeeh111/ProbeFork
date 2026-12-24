"""Shared release identities and strict input utilities."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "incentives"
JOINT = ROOT / "tools" / "joint"
TRAINING_POOL = ROOT / "results" / "datasets" / "matched.jsonl.gz"
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
BASES = ("count", "basis")
ASSIGN = ("signed", "priority", "peer", "paired", "evidence")
VARIANTS = tuple(f"{x}-{y}" for x in BASES for y in ASSIGN)
COHORTS = {"fresh": (61_000_000, 320), "homometric": (62_000_000, 128)}
PROTOCOL = "2949f47b2a4e363fb08ed4eda8375a137bfca05a4b3464f93dcb653144923cb0"
TRAINER = "f7ad4b0f495aef684e9e62aaf08ea9dfe497494270222b016c5389e490afcc5b"
CIRCUITS = "08e0d6c3f4215b4cff267cfb6b8d020eadfa11b2dbc3ab3e7515dc83a680cebc"
PINS = {
    "experiments/incentives/PROTOCOL.md": PROTOCOL,
    "experiments/incentives/panels.json": "ea602d3103e8816b592d53a5d2570c65febfc32e2f9035e9e56e76fa23be3ebc",
    "tools/joint/SHA256SUMS": "4580ccb9c2ec08bbbc432dbe7d3650901987a82f41b59649be723c1aeb867787",
    "results/datasets/matched.jsonl.gz": CIRCUITS,
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def object_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as opened:
        for line in opened:
            yield json.loads(line)


def get_pins():
    for path, expected in PINS.items():
        require(digest(ROOT / path) == expected, f"changed study input {path}")
    files = {}
    for line in (JOINT / "SHA256SUMS").read_text().splitlines():
        identity, name = line.split("  ", 1)
        require(name not in files, f"repeated joint input {name}")
        files[name] = identity
    return files


def arrays(path, specification):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        require(sorted(saved.files) == sorted(specification), f"missing or extra fields in {path}")
        out = {k: saved[k] for k in specification}
    for key, (shape, dtype) in specification.items():
        arr = out[key]
        require(arr.shape == shape and arr.dtype == dtype, f"bad shape or type for {key} in {path}")
    return out


def check_log(log, name, seed):
    config = dict(
        n=16,
        mode=name,
        seed=seed,
        width=7,
        parameters=22,
        batch=48,
        steps=384,
        grad_clip=1.0,
        horizons=[3, 4],
        lr=0.06,
        code=TRAINER,
        protocol=PROTOCOL,
        training=CIRCUITS,
    )
    require(log["config"] == config, f"training metadata for {name} {seed}")
    require([w["step"] for w in log["progress"]] == [1, *range(32, 385, 32)], "window roster")
    require(log["weights"] == log["progress"][-1]["parameters"], "terminal weight drift")
