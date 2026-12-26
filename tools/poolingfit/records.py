"""Recompute the meaning of the training files, including every sampled live set."""

from __future__ import annotations

import math

import numpy as np

from tools.bindingfit import DESIGN as BASE
from tools.bindingfit import PROJECTION, digest, require
from tools.bindingfit.records import SCRIPTS, decode, load, same, samples

from . import DESIGN, MODES, PLAN, POOLS, pool

LOCAL = {
    "model.py": "58c0f8486a47e569cb7f33b347e1d6210e5e0c7acf5d40f2aeaabaa0cfdcf3fe",
    "train.py": "821d3e553f4205fab849ba9c94142ee184622fbbf234c1f4377f6bfe9a77c69b",
}
SOURCES = {**{f"binding/{key}": pin for key, pin in SCRIPTS.items()}, **LOCAL}


def check_design(folder, seeds, pilot):
    for base, mapping in ((BASE, SCRIPTS), (DESIGN, LOCAL)):
        for name, code in mapping.items():
            require(digest(base / name) == code, "training source changed", name)
    design = {
        "protocol": PLAN,
        "sources": SOURCES,
        "seeds": list(seeds),
        "steps": 8 if pilot else 512,
        "parameters": 540,
        "pairs": 32,
        "pilot": pilot,
        "population": PROJECTION,
        "torch": "2.15.0",
        "numpy": "2.5.5",
    }
    same(decode((folder / "design.json").read_bytes()), design, "training configuration")
    expected = {f"{mode}-{seed}" for mode in MODES for seed in seeds}
    for name, files in {
        "draws": {f"{seed}.npz" for seed in seeds},
        "training": {f"{k}.npz" for k in expected},
        "fit": {f"{k}.npz" for k in expected} | {f"initial-{seed}.npz" for seed in seeds},
        "reports": {f"{k}.json" for k in expected},
    }.items():
        require({p.name for p in (folder / name).iterdir()} == files, "archive inventory", name)


def read_record(folder, seed, method, words, stream, initialization):
    key = f"{method}-{seed}"
    steps = len(stream[0])
    trained = folder / f"fit/{key}.npz"
    history = folder / f"training/{key}.npz"
    params, trace = load(trained), load(history)
    require(set(params) == set(initialization), "checkpoint keys", key)
    for k, p in params.items():
        require(p.dtype == np.float64 and p.shape == initialization[k].shape
                and np.isfinite(p).all(), "checkpoint", key, k)
    schema = {
        "loss": (steps,), "norm": (steps,), "reward": (steps, 64),
        "gradient_0": (540,), f"gradient_{steps-1}": (540,),
    }
    if method not in POOLS:
        schema.update(tests=(steps, 64, 3), multiplier=(steps, 64), baseline=(steps,))
    require(set(trace) == set(schema), "trace fields", key)
    for k, shape in schema.items():
        typ = np.int8 if k == "tests" else np.float64
        require(trace[k].dtype == typ and trace[k].shape == shape and np.isfinite(trace[k]).all(),
                "trace shape or type", key, k)
    score = trace["reward"]
    require(score.min() >= 0 and score.max() <= 1+1.e-14, "training reward range")
    norm = trace["norm"]
    require(norm.min() >= 0, "negative gradient norm")
    for i in (0, steps-1):
        target = norm[i]*min(1, 1/(norm[i]+1.e-6))
        require(abs(np.linalg.norm(trace[f"gradient_{i}"])-target) < 2.e-12,
                "inconsistent clipping", key, i)
    observed = {}
    if method in POOLS:
        require(np.allclose(-score.mean(1), trace["loss"], atol=1.e-14, rtol=0),
                "inconsistent exact loss")
    else:
        observed = samples(method, words, stream, trace)
    meta = decode((folder / f"reports/{key}.json").read_bytes())
    for field in ("cpu", "wall"):
        t = meta.pop(field)
        require(isinstance(t, float) and math.isfinite(t) and t > 0, "invalid duration", key)
    expected = {
        "seed": seed, "mode": method, "pool": pool(method), "mean": float(score.mean()),
        "measurements": observed.get("purchases"),
        "initial": digest(folder / f"fit/initial-{seed}.npz"),
        "draws": digest(folder / f"draws/{seed}.npz"),
        "design": digest(folder / "design.json"),
        "trained": digest(trained), "training": digest(history),
    }
    same(meta, expected, "fit report " + key)
    return params, trace, observed
