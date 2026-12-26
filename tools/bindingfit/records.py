"""Inspect training evidence and recover sampled reports directly from row predictions."""

from __future__ import annotations

import json
from hashlib import sha256
from math import isfinite

import numpy as np

from . import DESIGN, MODES, PLAN, PROJECTION, VIEWS, digest, require
from .optimizer import compare, manifest

SCRIPTS = {
    "data.py": "7aea74c189eef644774d7a6745c41715b09fb0724c10d786e2dd4c9dd78f7a92",
    "policy.py": "9272e07ef5967a2b2986300ff857d1ba1bc4fa863c0ac76146fdd2edad73e2b4",
    "train.py": "64942447a1f6d10860891291d419ea1b50cec1d7d10bb57363c7f4d71e69a151",
}


def decode(text):
    def unique(pairs):
        out = dict(pairs)
        require(len(pairs) == len(out), "duplicate JSON field")
        return out
    return json.loads(text, object_pairs_hook=unique)


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def same(actual, expected, label):
    require(encode(actual) == encode(expected), label)


def load(file):
    with np.load(file, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), "duplicate tensor", file)
        return {k: archive[k] for k in archive.files}


def inventory(folder, seeds, steps):
    for script, pin in SCRIPTS.items():
        require(digest(DESIGN / script) == pin, "source mismatch", script)
    design = decode((folder / "design.json").read_bytes())
    expected = {
        "scripts": SCRIPTS,
        "protocol": PLAN,
        "steps": steps,
        "pilot": tuple(seeds) == (233,),
        "numpy": "2.5.5",
        "torch": "2.15.0",
    }
    same(design, expected, "training design")
    fits = {f"{mode}-{seed}" for mode in MODES for seed in seeds}
    roster = {
        "draws": {f"{seed}.npz" for seed in seeds},
        "fit": {f"{k}.npz" for k in fits} | {f"initial-{seed}.npz" for seed in seeds},
        "reports": {f"{k}.json" for k in fits},
        "training": {f"{k}.npz" for k in fits},
    }
    for kind, names in roster.items():
        require({p.name for p in (folder / kind).iterdir()} == names, "file roster", kind)


def verify_inputs(folder, seed, initialization, stream):
    expected = {
        "indices": stream[0],
        "rows": stream[1],
        "noise_sha256": np.array(sha256(stream[2].tobytes()).hexdigest()),
    }
    compare(manifest(load(folder / f"draws/{seed}.npz")), manifest(expected), "draws")
    compare(manifest(load(folder / f"fit/initial-{seed}.npz")), manifest(initialization),
            "initialization")


def samples(method, words, stream, records):
    """Reconstruct every live set, using no learned scores or terminal evidence."""
    ids, names, _ = stream
    tests = records["tests"]
    n = tests.shape[0]
    arms = (ids[..., None]*2 + np.arange(2)).reshape(n, 64)
    menus = words[arms]
    selected = np.take_along_axis(menus, np.repeat(names, 2, axis=1)[..., None], axis=2)
    live = np.ones_like(menus, dtype=bool)
    spent = np.zeros((n, 64), dtype=np.uint8)
    require((tests >= -1).all() and (tests < 5).all(), "illegal action")
    for j in range(3):
        active = live.sum(-1) > 1
        chosen = tests[..., j]
        require(np.array_equal(active, chosen >= 0), "incorrect purchase count")
        bit = (1 << np.maximum(chosen, 0)).astype(np.uint8)[..., None]
        reading = (menus & bit) == (selected & bit)
        require(np.array_equal((live & ~reading).any(-1), active), "nonseparating purchase")
        live &= reading
        spent += active
    reward = (live.sum(-1) == 1).astype(np.float64)
    require((live.sum(-1) > 0).all(), "lost sampled name")
    require(np.array_equal(reward, records["reward"]), "terminal payoff")
    prior = np.empty(n)
    prior[0] = 0.5
    for i in range(1, n):
        prior[i] = prior[i-1]*0.95 + reward[i-1].mean()*0.05
    require(np.array_equal(prior, records["baseline"]), "moving baseline")
    credit = reward-prior[:, None]
    if method == "partner":
        a = credit[:, 0::2].copy()
        b = credit[:, 1::2].copy()
        credit[:, 0::2] -= 0.5*b
        credit[:, 1::2] -= 0.5*a
    require(np.array_equal(credit, records["multiplier"]), "credit assignment")
    return {
        "purchases": int(spent.sum()),
        "wins": int(reward.sum()),
        "stops": [int(np.count_nonzero(spent == j)) for j in (1, 2, 3)],
    }


def training_record(folder, seed, method, words, stream, initial):
    """Validate source versions, shapes, timing fields and logged summary statistics."""
    key = f"{method}-{seed}"
    n = len(stream[0])
    fit = folder / f"fit/{key}.npz"
    path = folder / f"training/{key}.npz"
    params, rec = load(fit), load(path)
    require(set(params) == set(initial), "incorrect parameter names")
    for name, t in params.items():
        require(t.shape == initial[name].shape and t.dtype == np.float64
                and np.isfinite(t).all(), "parameter schema", key, name)
    fields = {
        "loss": (n,),
        "reward": (n, 64),
        "norm": (n,),
        "gradient_0": (540,),
        f"gradient_{n-1}": (540,),
    }
    if method not in VIEWS:
        fields.update(tests=(n, 64, 3), baseline=(n,), multiplier=(n, 64))
    require(set(fields) == set(rec), "trace keys", key)
    for name, shape in fields.items():
        typ = np.int8 if name == "tests" else np.float64
        require(rec[name].shape == shape and rec[name].dtype == typ
                and np.isfinite(rec[name]).all(), "trace schema", key, name)
    reward = rec["reward"]
    require((reward >= 0).all() and (reward <= 1+1e-14).all(), "reward range", key)
    require((rec["norm"] >= 0).all(), "negative norm", key)
    counts = {}
    if method in VIEWS:
        require(np.allclose(-reward.mean(1), rec["loss"], atol=1e-14, rtol=0),
                "integrated loss", key)
    else:
        counts = samples(method, words, stream, rec)
    for i in (0, n-1):
        val = rec["norm"][i]
        want = val*min(1.0, 1.0/(val+1e-6))
        require(abs(np.linalg.norm(rec[f"gradient_{i}"]) - want) < 1e-12, "gradient clip", key)
    spec = {
        "protocol": PLAN, "population": PROJECTION,
        "mode": method, "seed": seed, "steps": n, "pairs": 32, "parameters": 540,
        "script": SCRIPTS, "draws": digest(folder / f"draws/{seed}.npz"),
        "view": method if method in VIEWS else "joint",
        "update": "exact" if method in VIEWS else "sampled",
    }
    report = decode((folder / f"reports/{key}.json").read_bytes())
    for k in ("wall", "cpu"):
        value = report.pop(k)
        require(type(value) is float and isfinite(value) and value > 0, "invalid duration", key)
    summary = {
        "config": spec,
        "initial": digest(folder / f"fit/initial-{seed}.npz"),
        "fit": digest(fit), "training": digest(path),
        "first": float(reward[0].mean()), "last": float(reward[-1].mean()),
        "average": float(reward.mean()), "measured": counts.get("purchases"),
    }
    same(report, summary, "fit metadata " + key)
    return params, rec, counts
