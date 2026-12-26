"""Decode the fixed public tables and terminal records without the environment."""

import gzip
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = "results/temperature"
POLICIES = ("smol", "random", "entropy", "rollout")
PINS = {
    "experiments/temperature/PROTOCOL.md": "a3ebd018e999fdb220da3a6ac433c527cb4b19dd52c2ee67e67830018fbbce86",
    "experiments/temperature/cohorts.json": "74171d9da0a6fe4fac333669dde4ef4622e275e7b5f57a1e5ea4b2369670ed1c",
    "experiments/run.json": "d10c6418d2e2eb440c166708dfe0b81461fd27fbe5e32b8b9520bb9918cd9e99",
}


def check(condition, name):
    if not np.all(condition):
        raise ValueError(name)


class Inputs:
    """Record digests of precisely the bytes decoded, before using their contents."""

    def __init__(self, root=ROOT):
        self.root = root
        self.digests = {}
        for path, expected in PINS.items():
            self.read(path)
            check(self.digests[path] == expected, "protocol drift: " + path)
        self.cohorts = json.loads(self.read("experiments/temperature/cohorts.json"))
        self.seeds = json.loads(self.read("experiments/run.json"))["seeds"]
        fitted = []
        for seed in self.seeds:
            reader = json.loads(self.read(f"results/readers/reader-{seed}.json"))
            check(reader["seed"] == seed, "reader ID")
            fitted.append(reader["temperature"])
        self.original = np.array(fitted, dtype=np.float64)
        check(np.isfinite(self.original) & (self.original > 0), "original temperatures")

    def read(self, relative):
        data = (self.root / relative).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        check(self.digests.setdefault(relative, digest) == digest, "input changed: " + relative)
        return data

    def archive(self, key):
        spec = self.cohorts[key]
        data = gzip.decompress(self.read(f"{BASE}/data/{key}.jsonl.gz"))
        systems = [json.loads(line) for line in data.splitlines()]
        check(len(systems) == spec["count"], "cohort size")
        expected = {
            "domain": spec["domain"],
            "mode": spec["mode"],
            "kind": "paired",
            "n": 16,
            "m": 6,
            "budget": 3,
        }
        previous = spec["start"] - 1
        for system in systems:
            check(expected.items() <= system.items(), "instrument metadata")
            check(system["seed"] > previous, "generation order")
            previous = system["seed"]
        ids = [str(system["id"]) for system in systems]
        check(len(set(ids)) == len(ids), "duplicate system ID")
        cols = np.array([[s["columns"][a] for a in ("left", "right")] for s in systems])
        check(cols.shape == (len(systems), 2, 7), "catalog table dimensions")
        check((0 <= cols) & (cols < 65536), "catalog column range")
        with np.load(io.BytesIO(self.read(f"{BASE}/records/{key}.npz")), allow_pickle=False) as z:
            check(np.array_equal(z["ids"].astype(str), ids), "record order")
            check(np.array_equal(z["seeds"], self.seeds), "seed order")
            check(np.array_equal(z["policies"].astype(str), POLICIES), "policy order")
            check(np.array_equal(z["columns"], cols), "record table mismatch")
            return reconstruct(z, len(self.seeds))


@dataclass
class Reports:
    # Axes are deployment, reader, system and history. Logits have a final class axis.
    logits: np.ndarray
    truth: np.ndarray
    spent: np.ndarray
    exact: np.ndarray
    accepted: np.ndarray


BITS = np.left_shift(np.uint32(1), np.arange(16, dtype=np.uint32))
FULL = np.uint32(65535)


def cells(columns):
    """Partition each instrument by equality of all seven predicted answers."""
    answers = ((columns[..., None] & BITS) != 0).astype(np.uint8)
    words = np.packbits(answers, axis=-2).squeeze(-2)
    same = words[..., :, None] == words[..., None, :]
    return (same * BITS).sum(axis=-1, dtype=np.uint32)


def reconstruct(z, nseed):
    """Intersect observed response sets and grade the actual three-way report."""
    cols = z["columns"]
    n = len(cols)
    shape = (len(POLICIES), nseed, n, 2, 2, 16)

    def field(name, dtype, suffix=()):
        data = z[name]
        check(data.shape == shape + suffix and data.dtype == dtype, name + " shape or dtype")
        return data

    check(cols.dtype == np.uint32 and cols.shape == (n, 2, 7), "table shape or dtype")
    whole = cells(cols)
    supplied = z["cell"]
    check(supplied.dtype == np.uint32 and np.array_equal(whole, supplied), "full word class")
    trace = field("traces", np.int8, (4,))
    check((trace >= -1) & (trace < 7), "action range")
    check(trace[1:, 1:] == trace[1:, :1], "seed-dependent classical tree")
    spent = (trace >= 0).sum(axis=-1, dtype=np.int8)
    check(spent == field("spent", np.int8), "purchase count")
    budget = np.array([3, 4])[:, None, None]
    check(spent <= budget, "budget exceeded")
    system = np.arange(n)[:, None, None, None]
    arm = np.arange(2)[:, None]

    def column(index):
        return cols[system, arm, index.clip(min=0)]

    live = np.full(shape, FULL)
    masks = np.arange(1, 65536, dtype=np.int32)
    first = np.zeros(65536, dtype=np.intp)
    first[1:] = np.log2(masks & -masks).astype(np.intp)
    for k, action in enumerate(np.moveaxis(trace, -1, 0)):
        checked = action >= 0
        check(checked == (k < spent), "padding before final action")
        # All names in the same observed branch must choose its first name's action.
        check(action == np.take_along_axis(action, first[live], axis=-1), "anticipation")
        menu = column(action)
        consistent = np.where((menu & BITS) != 0, menu, FULL ^ menu)
        narrowed = live & consistent
        check(~checked | (narrowed != live), "uninformative purchase")
        live[checked] = narrowed[checked]
    check(live == field("live", np.uint32), "terminal survivor mask")
    conclusive = live == whole[:, None]
    check((spent == budget) | conclusive, "premature stop")
    truth = np.where(conclusive, live != BITS, 2).astype(np.int8)
    check(truth == field("truth", np.int8), "verdict label")
    logits = field("logits", np.float32, (3,)).astype(np.float64)
    check(np.isfinite(logits), "non-finite logits")
    verdict = logits.argmax(axis=-1)
    proposal = field("proposal", np.uint32)
    check(proposal <= FULL, "membership range")
    exact = proposal == live
    separator = field("separator", np.int8)
    check((separator >= -1) & (separator < 7), "separator range")
    part = live & column(separator)
    splits = (separator >= 0) & (part != 0) & (part != live)
    proof = np.where(verdict == 2, splits, separator == -1)
    accepted = exact & (truth == verdict) & proof
    check(accepted == field("accepted", np.bool_), "report validity")
    flat = shape[:3] + (64,)
    return Reports(
        logits.reshape(*flat, 3), *(x.reshape(flat) for x in (truth, spent, exact, accepted))
    )
