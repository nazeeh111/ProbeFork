"""Replay the original frozen numerical selector and supervised set reader."""

from __future__ import annotations

import ctypes
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors.numpy import load

from tools import check_contexts as ref
from tools.unknowncheck.inputs import digest, require

from .designs import HERE, ROOT, SEEDS

# Ordered (relative path, hash) pairs, recorded from the original release.
WEIGHTS = "ade75ab083c441fec51b62ece4f486c6c5503ecb6a4df415e2239209ab22c950"


def build():
    with NamedTemporaryFile(prefix="temperatureplay-", suffix=".so") as tmp:
        lib = Path(tmp.name)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-O3",
                "-fPIC",
                "-shared",
                str(HERE / "aggregate.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        native = ctypes.CDLL(str(lib))

    def buf(kind):
        return np.ctypeslib.ndpointer(dtype=kind, flags=("C_CONTIGUOUS", "ALIGNED"))

    size = ctypes.c_int
    u32, u8, f32, f64 = map(buf, (np.uint32, np.uint8, np.float32, np.float64))
    native.summaries.argtypes = [size, u32, u32, size, f32]
    native.pool.argtypes = [size, u8, u8, f64, f64]
    native.summaries.restype = native.pool.restype = None
    return native


def frozen():
    ref.load_numeric(strict=True)
    torch = ref.torch
    roster, models = [], []
    for seed in SEEDS:
        pair = []
        for prefix in ("weights/smol", "readers/reader"):
            file = f"results/{prefix}-{seed}.safetensors"
            raw = (ROOT / file).read_bytes()
            roster.append([file, sha256(raw).hexdigest()])
            pair.append(load(raw))
        weights, params = pair
        actor = ref.actor(seed, {k: weights[k] for k in ("gate", "base", "norm")})
        actor.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        models.append((actor.eval(), Reader(params)))
    require(digest(roster) == WEIGHTS, "frozen checkpoints changed")
    return models


def features(native, cols, live, h):
    n = len(live)
    require(
        0 < n <= 1024
        and 1 <= h <= 4
        and cols.shape == (n, 7)
        and live.shape == (n,)
        and live.max() <= 65535
        and live.min() > 0,
        "bad feature input",
    )
    out = np.zeros((n, 7, 34), np.float32)
    native.summaries(n, cols, live, h, out)
    return out


def select(native, actor, cols, live, h):
    torch = ref.torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(cols), 1024):
            c, s = cols[i : i + 1024], live[i : i + 1024]
            mat = features(native, c, s, h)
            mask = c & s[:, None]
            valid = (mask != 0) & (mask != s[:, None])
            scores = ref.logits(actor, torch.from_numpy(mat), valid)
            out.append(scores.argmax(1).numpy())
    return np.concatenate(out)


def pooled(native, edge, mismatch, distance):
    n = len(mismatch)
    require(
        0 < n <= 4096
        and mismatch.shape == (n, 16)
        and distance.shape == (n, 16, 16)
        and mismatch.max() <= 7
        and distance.max() <= 7
        and edge.shape == (1024, 12),
        "bad message index",
    )
    out = np.empty((n, 16, 24), np.float64)
    native.pool(n, mismatch, distance, edge, out)
    return out


class Reader:
    """Independent float64 inference, adapted from the archived-data referee replay."""

    def __init__(self, params):
        self.params = {k: v.astype(np.float64) for k, v in params.items()}
        # Every input to the two edge layers has one of these 1,024 values.
        rows = np.indices((8, 8, 8, 2)).reshape(4, -1).T / np.array([7, 7, 7, 1.0])
        self.edge = np.ascontiguousarray(self.layer(self.layer(rows, "edge.0"), "edge.2"))

    def layer(self, x, name, hidden=True):
        v = x @ self.params[name + ".weight"].T + self.params[name + ".bias"]
        return v / (1 + np.exp(-v)) if hidden else v

    def forward(self, values):
        nodes = self.layer(values, "vertex.0")
        summary = np.concatenate([nodes.max(1), nodes.mean(1)], axis=1)
        logits = self.layer(self.layer(summary, "verdict.0"), "verdict.2", False)
        members = self.layer(nodes, "members", False)[..., 0]
        return logits, (members >= 0) @ (1 << np.arange(16))

    def read(self, native, mismatch, distance):
        """Each query uses only 16 mismatch counts and its menu's pair distances.

        Flatten the system and arm axes and cache repeated inputs within each menu.
        The key has 16 three-bit fields followed by the menu index.
        """
        s, b, a, r, k = mismatch.shape[-5:]
        require((b, a, r, k) == (2, 2, 16, 16) and s < 32768, "reader dimensions")
        require(mismatch.max() <= 4, "unpaid disagreement")
        index = np.arange(2 * s, dtype=np.uint64).reshape(s, 1, 2, 1)
        shifts = 3 * np.arange(16, dtype=np.uint64)
        keys = (index << 48) | (mismatch @ (np.uint64(1) << shifts))
        unique, inverse = np.unique(keys.reshape(-1), return_inverse=True)
        menu = unique >> 48
        mis = ((unique[:, None] >> shifts) & 7).astype(np.uint8)
        dist = distance.reshape(2 * s, 16, 16)
        logits, proposal = np.empty((len(unique), 3)), np.empty(len(unique), np.uint32)
        for i in range(0, len(unique), 2048):
            sl = slice(i, i + 2048)
            msg = pooled(native, self.edge, mis[sl], dist[menu[sl]])
            logits[sl], proposal[sl] = self.forward(msg)
        return (
            logits[inverse].reshape(*keys.shape, 3),
            proposal[inverse].reshape(keys.shape),
            len(unique),
        )
