"""Bind catalogue rows to off-policy feature banks, logits and row histories."""

import json
from hashlib import sha256

import numpy as np

from tools.pairaudit.cohorts import encode, raw
from tools.transfercheck import models

from . import ROOT, SEEDS, require
from .geometry import Menus, histories
from .policies import SCORES, controls, play
from .population import PINS


def read(path):
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), f"duplicate array at {path.name}")
        return {key: f[key] for key in f.files}


def fingerprint(data):
    result = sha256()
    for key in sorted(data):
        a = data[key]
        result.update(encode([key, a.dtype.str, a.shape]))
        result.update(a.tobytes())
    return result.hexdigest()


def checkpoints(recorded=False):
    """Authenticate the 36 original fits and reconstruct the 12 initial networks."""
    ledger = ROOT / "results/audit/provenance/ledger.json"
    source = ROOT / "results/models/smol-bank.npz"
    require(raw(ledger) == models.LEDGER and raw(source) == models.BANK, "original model sources")
    authentic = json.loads(ledger.read_bytes())["inputs"]
    files, states = {}, {}
    if not recorded:
        import torch

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        with np.load(source, allow_pickle=False) as x:
            activations = {k: torch.from_numpy(x[k]) for k in models.PROMPTS}
    for label in SCORES:
        mode, num = label.split(":")
        if mode != "smol_init":
            path = ROOT / "results/weights" / f"{mode}-{num}.safetensors"
            files[path.name] = raw(path)
            require(files[path.name] == authentic["weights/" + path.name], f"weight file {label}")
        if recorded:
            continue
        if mode == "smol_init":
            states[label] = models.initial(torch, int(num), activations)
        else:
            states[label], _ = models.fitted(torch, mode, int(num), ROOT, authentic, activations)
    return files, states


def verify_scores(data, states):
    require(set(data) == {"bank", "logits", "names"}, "score fields")
    require(tuple(data["names"].tolist()) == SCORES, "score roster")
    x, y = data["bank"], data["logits"]
    require(
        y.shape == (len(SCORES), len(x))
        and x.dtype == y.dtype == np.dtype("<f4")
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "score arrays",
    )
    if states:
        import torch

        bank = torch.from_numpy(x)
        with torch.no_grad():
            for label, saved in zip(SCORES, y, strict=True):
                computed = models.predict(torch, states[label], bank)
                require(computed.tobytes() == saved.tobytes(), f"CPU score mismatch for {label}")
    return x, y


def panel(folder, pool, cohort, b, arm, states):
    file = f"{cohort}-{b}-{arm}.npz"
    data, scores = (read(folder / key / file) for key in ("paths", "scores"))
    menus = Menus([row["columns"][arm] for row in pool])
    slot = np.array([row["family"]["slot"] for row in pool])
    ids = np.array([row["id"] for row in pool])
    bank, logits = verify_scores(scores, states)
    graph = histories(menus, b, bank)
    opened = np.array([np.count_nonzero(layer.k > 1) for layer in graph[:-1]])
    fixed, subset = menus.fixed(b)
    expected = controls(graph, subset, slot)
    expected.update(
        ids=ids,
        columns=menus.cols,
        cell=menus.cell,
        slot=slot,
        fixed=fixed,
        subset=subset,
        states=opened,
    )
    require(set(data) == {*expected, "names", "stages", "traces", "live"}, f"fields at {file}")
    for k, value in expected.items():
        require(np.array_equal(data[k], value), f"reference {k} differs at {file}")
    metrics = play(menus, graph, logits, data)
    entry = {
        "paths": fingerprint(data),
        "scores": fingerprint(scores),
        "histories": opened.tolist(),
        "vectors": len(bank),
        "episodes": data["live"].size,
    }
    return metrics, entry


def manifest(folder, weights, entries):
    ref = json.loads((folder / "evaluation.json").read_bytes())
    for key in ("scores", "paths"):
        require({p.name for p in (folder / key).glob("*.npz")} == set(entries), f"unexpected {key}")
    expected = {
        "schema": 1,
        "seeds": SEEDS,
        "checkpoints": weights,
        "panels": entries,
        "protocol": PINS["handoff/PROTOCOL.md"],
        "cohorts": PINS["handoff/cohorts.json"],
        "exclude": {p.name: raw(p) for p in (ROOT / "results/datasets").glob("*.jsonl.gz")},
        "data": {p.name: raw(p) for p in (folder / "data").glob("*.jsonl.gz")},
    }
    require(len(expected["data"]) == 3 and encode(ref) == encode(expected), "evaluation manifest")
