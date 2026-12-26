"""Check the stored run and independently replay all visited evidence sets."""

from __future__ import annotations

import json
import math

import numpy as np

from . import EXACT, METHODS, PLAN, STUDY, digest, require
from .circuits import encoding
from .optimizer import compare, manifest
from .streams import draw_arrays

CATALOG = "224038a16baa384f90d96fb65ca4d22c29785141df68de698ae09e62574c93b9"
SOURCES = {
    "cohorts.json": "03d9d8fba0e93a921c972b734f406a0e01053f2dd88e8dca28d974fcce4700c1",
    "data.py": "38979c9261effc981b69f53c19c7c4acd9465b14c7b5baf31aafecf15b420168",
    "model.py": "3ecca955ef87b9a31d150fd911325b8bd1f609e4e0691301e52b5a6990352d4c",
    "train.py": "658844d943ee7adc4b01a688eb2d9cf427ecace892851120de3077a8c3130472",
}


def read(path):
    def unique(items):
        record = dict(items)
        require(len(record) == len(items), "duplicate key", path)
        return record
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate array", path)
        return {k: z[k] for k in z.files}


def roster(folder, seeds):
    for name, expected in SOURCES.items():
        require(digest(STUDY / name) == expected, "changed source", name)
    keys = {f"{method}-{seed}" for method in METHODS for seed in seeds}
    for tag, titles, suffix in (("reports", keys, "json"), ("training", keys, "npz"),
                                ("fit", keys, "npz"), ("draws", seeds, "npz")):
        expected = {f"{k}.{suffix}" for k in titles}
        require(expected == {x.name for x in (folder/tag).iterdir()}, "inventory", tag)


def draw_check(folder, seed, stream):
    saved = load(folder / f"draws/{seed}.npz")
    compare(manifest(saved), manifest(draw_arrays(stream)), "exogenous inputs")


def sampled(method, words, stream, trace):
    """Use the history for decisions. Condition on the hidden setting only to grade Assisted."""
    ids, names, _ = stream
    histories = trace["actions"].reshape(-1, 3)
    require((histories >= -1).all() and (histories < 7).all(), "invalid action index")
    n = len(histories)
    rows = np.arange(n)
    observed = words[ids.ravel().repeat(2)]
    arms = rows % 2
    secret = observed[rows, arms*16+names.ravel().repeat(2)]
    live = np.ones_like(observed, dtype=bool)
    spent = np.zeros(n, dtype=np.int8)
    beyond = 0
    for d in range(3):
        running = np.any(live & (observed != secret[:, None]), axis=-1)
        action = histories[:, d]
        require(np.array_equal(action >= 0, running), "wrong stop", d)
        before = live.reshape(n, 2, 16).any(1).sum(1)
        beyond += int(np.sum((before == 1) & running))
        bit = (1 << np.maximum(action, 0)).astype(np.uint8)[:, None]
        agree = ((observed ^ secret[:, None]) & bit) == 0
        require(np.array_equal((live & ~agree).any(-1), running), "nonsplitting action", d)
        live &= agree
        spent += running
    by_arm = live.reshape(n, 2, 16)
    counts = by_arm.sum(2)
    require((counts[rows, arms] >= 1).all(), "lost actual specimen")
    public = by_arm.any(1).sum(1) == 1
    assisted = counts[rows, arms] == 1
    shared_word = ~np.any(live & (observed != secret[:, None]), axis=1)
    require((~public | assisted).all(), "invalid score relation")
    reward = (assisted if method == "informed" else public).reshape(len(ids), 64)
    require(np.array_equal(reward, trace["rewards"]), "wrong terminal reward", method)
    baseline = np.empty(len(ids))
    baseline[0] = 0.5
    for i in range(1, len(ids)):
        baseline[i] = 0.95*baseline[i-1] + 0.05*reward[i-1].mean()
    require(np.array_equal(trace["baseline"], baseline), "stale baseline")
    center = reward - baseline[:, None]
    expected = center.copy()
    if method == "partner":
        expected[:, ::2] -= 0.5*center[:, 1::2]
        expected[:, 1::2] -= 0.5*center[:, ::2]
    require(np.array_equal(trace["multiplier"], expected), "credit assignment")
    mixed = (counts > 0).all(1) & ((counts == 1).sum(1) == 1)
    code = public*4 + assisted*2 + shared_word
    return {
        "purchases": int(spent.sum()),
        "wins": int(reward.sum()),
        "purchases_after_specimen_proof": beyond,
        "assisted_depends_on_setting": int(mixed.sum()),
        "stop_at": np.bincount(spent, minlength=4).tolist(),
        "specimen_assisted_joint": np.bincount(code, minlength=8).tolist(),
    }


def check_record(folder, seed, method, words, stream, initial):
    stem = f"{method}-{seed}"
    n = len(stream[0])
    fit_file = folder / f"fit/{stem}.npz"
    history = folder / f"training/{stem}.npz"
    final = load(fit_file)
    trace = load(history)
    require(initial.keys() == final.keys(), "parameter roster", stem)
    for k, x in final.items():
        require(x.dtype == np.float64 and x.shape == initial[k].shape and np.isfinite(x).all(),
                "parameter", k, stem)
    shape = {
        "rewards": (n, 32 if method in EXACT else 64), "loss": (n,), "norm": (n,),
        "first": (720,), "last": (720,),
    }
    if method not in EXACT:
        shape.update(actions=(n, 64, 3), multiplier=(n, 64), baseline=(n,))
    require(trace.keys() == shape.keys(), "training fields", stem)
    for k, dim in shape.items():
        dtype = np.int8 if k == "actions" else np.float64
        x = trace[k]
        require(x.dtype == dtype and x.shape == dim and np.isfinite(x).all(), "shape or type", k)
    reward = trace["rewards"]
    require(reward.min() >= 0. and reward.max() <= 1.+1.e-13, "invalid reward range")
    require(trace["norm"].min() >= 0, "negative gradient norm")
    for k, pos in (("first", 0), ("last", -1)):
        magnitude = trace["norm"][pos]
        after = magnitude*min(1., 1./(magnitude+1.e-6))
        require(abs(np.linalg.norm(trace[k])-after) < 2.e-12, "clip mismatch", stem)
    tally = {}
    if method in EXACT:
        require(np.allclose(-reward.mean(1), trace["loss"], rtol=0, atol=1.e-14), "exact loss")
    else:
        tally = sampled(method, words, stream, trace)
    meta = read(folder / f"reports/{stem}.json")
    for k in ("cpu", "wall"):
        duration = meta.pop(k)
        require(isinstance(duration, float) and math.isfinite(duration) and duration > 0,
                "invalid measured duration", stem)
    expected = {
        "config": {
            "draws": digest(folder / f"draws/{seed}.npz"),
            "mode": method, "parameters": 720, "protocol": PLAN, "seed": seed,
            "source": SOURCES, "steps": n, "systems": 32, "training": CATALOG,
        },
        "training": digest(history), "fit": digest(fit_file),
        "purchases": tally.get("purchases"), "torch": "2.15.0", "numpy": "2.5.5",
    }
    require(encoding(expected) == encoding(meta), "report mismatch", stem)
    return final, trace, tally
