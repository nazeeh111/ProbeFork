"""Bind each archived report to its independently reconstructed evidence."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from tools.unknowncheck.inputs import require

from .actions import exact, replay
from .designs import ARMS, POLICIES, SEEDS

# Upper bound on absolute raw-logit deviation accepted in a float64 replay of
# the archived float32 model. The winning class and membership must match exactly.
LIMIT = 5e-5


def archive(path, records):
    n = len(records)
    shape = (4, 12, n, 2, 2, 16)
    specification = {
        "columns": ((n, 2, 7), np.uint32),
        "cell": ((n, 2, 16), np.uint32),
        "truth": (shape, np.int8),
        "proposal": (shape, np.uint32),
        "live": (shape, np.uint32),
        "spent": (shape, np.int8),
        "accepted": (shape, bool),
        "separator": (shape, np.int8),
        "traces": ((*shape, 4), np.int8),
        "logits": ((*shape, 3), np.float32),
    }
    fields = {"ids", "policies", "seeds", *specification}
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == fields and len(f.files) == len(fields), "record fields")
        d = {k: f[k] for k in fields}
    for k, (shape, dtype) in specification.items():
        require(d[k].shape == shape and d[k].dtype == dtype, "array shape or type", k)
    require(d["ids"].tolist() == [r["id"] for r in records], "archive ids")
    require(d["policies"].tolist() == list(POLICIES), "policy roster")
    require(d["seeds"].dtype.kind in "iu" and d["seeds"].tolist() == list(SEEDS), "seeds")
    require(np.isfinite(d["logits"]).all(), "nonfinite reader score")
    require((d["proposal"] <= 65535).all(), "invalid proposal bits")
    cols = np.asarray([[r["columns"][a] for a in ARMS] for r in records], dtype=np.uint32)
    exact(cols, d["columns"], "saved measurements")
    return d


def geometry(cols):
    """Encode all seven noiseless responses of each candidate as a binary word."""
    bits = ((cols[..., None] >> np.arange(16, dtype=np.uint32)) & 1).astype(np.uint8)
    words = (bits << np.arange(7, dtype=np.uint8)[:, None]).sum(-2, dtype=np.uint8)
    diff = words[..., :, None] ^ words[..., None, :]
    cells = (diff == 0) @ (1 << np.arange(16, dtype=np.uint32))
    return diff, cells


def reports(traces, diff, cells):
    """Project each word onto paid coordinates only, then count disagreements."""
    require((traces >= -1).all() and (traces <= 6).all(), "out-of-range measurement")
    picks = np.where(traces == -1, 0, 1 << np.maximum(0, traces)).sum(-1, dtype=np.uint8)
    paid = np.bitwise_count(picks)
    exact(paid, (traces >= 0).sum(-1), "repeated measurement")
    mismatch = np.bitwise_count(picks[..., None] & diff[:, None])
    live = (mismatch == 0) @ (1 << np.arange(16, dtype=np.uint32))
    closed = live == cells[:, None]
    truth = np.where(closed, np.bitwise_count(live) != 1, 2)
    return paid, live, truth, mismatch


def grade(cols, live, truth, proposed, verdict):
    """For a refusal the first separating test in the proposed set is the witness."""
    yes = proposed[..., None] & cols[:, None, :, None, :]
    split = (yes != 0) & (yes != proposed[..., None])
    witness = np.where((verdict == 2) & split.any(-1), split.argmax(-1), -1)
    accepted = (live == proposed) & (truth == verdict) & ((verdict != 2) | (witness >= 0))
    return witness, accepted


def verify_reader(native, reader, d, j, diff, cells):
    slot = (slice(None), j)
    paid, live, truth, mismatch = reports(d["traces"][slot], diff, cells)
    exact(paid, d["spent"][slot], "charge", j)
    exact(live, d["live"][slot], "survivors", j)
    exact(truth, d["truth"][slot], "truth", j)
    raw, proposed, queries = reader.read(native, mismatch, np.bitwise_count(diff))
    exact(proposed, d["proposal"][slot], "membership", j)
    actual = d["logits"][slot]
    verdict = raw.argmax(-1)
    exact(verdict, actual.argmax(-1), "winning verdict", j)
    delta = float(np.max(np.abs(raw - actual)))
    require(delta <= LIMIT, "reader logit deviation", j, delta)
    separator, accepted = grade(d["columns"], live, truth, proposed, verdict)
    exact(separator, d["separator"][slot], "separator", j)
    exact(accepted, d["accepted"][slot], "acceptance", j)
    return delta, queries


def check(root, key, index, records, native, models):
    path = root / "records" / f"{key}.npz"
    d = archive(path, records)
    diff, cells = geometry(d["columns"])
    exact(cells, d["cell"], "complete response classes")
    nodes = replay(native, models, index, d["columns"], d["traces"])
    checks = [verify_reader(native, net, d, j, diff, cells) for j, (_, net) in enumerate(models)]
    return {
        "records": sha256(path.read_bytes()).hexdigest(),
        "selector_nodes": nodes,
        "histories": d["truth"].size,
        "purchases": int(d["spent"].sum()),
        "distinct_reader_inputs": sum(n for _, n in checks),
        "max_abs_logit_error": max(delta for delta, _ in checks),
    }
