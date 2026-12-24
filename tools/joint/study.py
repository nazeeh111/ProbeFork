"""Study population, immutable input checks and archive formats."""

from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results/datasets"
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
TRAIN = ("count", "pattern", "row", "frozen")
DEPLOY = (*TRAIN, "blind", "initial")
SYSTEMS = {"matched": 1536, "optics": 320, "circuit": 160, "rewire": 128, "wide": 96}
EVALUATE = tuple(name for name in SYSTEMS if name != "matched")
BUDGETS = (3, 4)
ARMS = ("left", "right")
STEPS = 384
BATCH = 48
LR = 0.06
PROTOCOL = "0e7959f44458f1c3ebca2eee905b0f479d312a333d93487be1c2c526e3c4b19d"
DIGESTS = {
    "matched": "08e0d6c3f4215b4cff267cfb6b8d020eadfa11b2dbc3ab3e7515dc83a680cebc",
    "optics": "3e7bf21a61315567e9c420d0c1dbc8f88136d72bb71c436ab44b383a382b75bd",
    "circuit": "29533d6c568da9307a507143f7b413369ab50e3de56c2cfea4398d2c9a21c616",
    "rewire": "fd5ad68abd3a08c86316f589db3ff058c18a82718055514a6fd8d9597d600fac",
    "wide": "04c14e995d06560f79f0f4ae86e111574b1b5be05ea732fa2237ecce6d3204e2",
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def panels(name: str) -> tuple[int, np.ndarray]:
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL, "changed protocol")
    path = DATA / f"{name}.jsonl.gz"
    require(digest(path) == DIGESTS[name], f"unexpected population in {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    n, m = (22, 10) if name == "wide" else (16, 7)
    require(len(rows) == SYSTEMS[name], "unexpected population size")
    require(
        all(r["n"] == n and r["id"] == f"{name}-{i:05d}" for i, r in enumerate(rows)),
        "wrong candidate count or identity",
    )
    values = np.asarray([[r["columns"][a] for a in ARMS] for r in rows], dtype=np.uint32)
    require(values.shape == (len(rows), 2, m), "unexpected dimensions")
    require((values < 2**n).all(), "unpacked bits outside candidate set")
    return n, values


def matrix(columns, n):
    return ((columns[:, None, :] >> np.arange(n, dtype=np.uint32)[None, :, None]) & 1).astype(
        np.float64
    )


def encode(membership):
    return (membership.astype(np.uint32) << np.arange(membership.shape[-1], dtype=np.uint32)).sum(
        -1, dtype=np.uint32
    )


def json_text(x) -> str:
    return json.dumps(x, allow_nan=False, sort_keys=True, indent=2) + "\n"


def emit(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode()
    if path.exists():
        require(path.read_bytes() == data, f"changed output at {path}")
        return
    tmp = path.with_suffix(".staging")
    with tmp.open("xb") as stream:
        stream.write(data)
    tmp.rename(path)


def arrays(path: Path):
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), "duplicate archive entry")
        return {k: f[k] for k in f.files}


def archive(path: Path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path if path.exists() else path.with_suffix(".wip.npz")
    if not candidate.exists():
        with candidate.open("xb") as f:
            np.savez_compressed(f, **values)
    saved = arrays(candidate)
    require(set(saved) == set(values), f"wrong array keys at {candidate}")
    for k, x in values.items():
        require(
            saved[k].dtype == x.dtype and np.array_equal(saved[k], x),
            f"array {k} disagrees at {candidate}",
        )
    if candidate != path:
        candidate.rename(path)
