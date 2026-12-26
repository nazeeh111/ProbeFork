"""Independent physical, decision and inference checks for the structure experiment."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from tools.refinecheck.search import checksum, digest, require
from tools.unknowncheck.inputs import canonical

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POPULATIONS = ("circuit", "shuffle", "iid", "fixed")
METHODS = ("plan", "sample")
SEEDS = range(27101, 27125)
COPIES = (1, 2)
SOURCES = {
    "structure/PROTOCOL.md": "887f66f8a7663e8caa82505ecef0f2c5a0905ffa204ace8d5d15e8ae7e69286f",
    "placement/DATA.md": "1f97f613963cef82c682d0a3eacecaa39378ebe4301d06061a62790df4c49ce8",
    "placement/PROTOCOL.md": "8e36d69a8d840fcb76b1ebd08891cda8dc8606477382f595605f98eec5018007",
    "refinement/PROTOCOL.md": "425849aff9df3e133b0177376dff93e11ed5592995e5c20d6ecf8f992c47b621",
    "temperature/PROTOCOL.md": "a3ebd018e999fdb220da3a6ac433c527cb4b19dd52c2ee67e67830018fbbce86",
    "temperature/cohorts.json": "74171d9da0a6fe4fac333669dde4ef4622e275e7b5f57a1e5ea4b2369670ed1c",
}


def pin():
    for name, expected in SOURCES.items():
        require(digest(ROOT / "experiments" / name) == expected, "specification drift", name)


def logical(value):
    return sha256(canonical(value).encode()).hexdigest()


def fingerprint(arrays):
    return {
        k: {"dtype": v.dtype.str, "shape": list(v.shape), "sha256": checksum(v)}
        for k, v in arrays.items()
    }


def equal(actual, expected, *key):
    if not np.array_equal(actual, expected):
        a, b = np.asarray(actual), np.asarray(expected)
        require(a.shape == b.shape, "dimensions", *key, a.shape, b.shape)
        at = np.unravel_index(np.argmax(a != b), a.shape)
        raise ValueError("value mismatch", *key, at, a[at], b[at])
