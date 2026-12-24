"""Derive policies and results before accessing any score or decision reference."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import TRAINING
from .aggregation import summarize, text_values
from .graph import corpus
from .models import inference, rounded
from .recursion import MEASURES, evaluate, policy_order


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def recompute(out: Path | dict, *, verbose=True):
    if isinstance(out, Path):
        out.mkdir(parents=True, exist_ok=False)
    graphs, bank = corpus()
    if verbose:
        print("Feature bank", bank.shape, digest(bank), flush=True)
    direct, pins, logits = inference(bank)
    ticks = rounded(logits)
    names = policy_order(direct)
    scores = {"features": bank, "logits": logits, "ticks": ticks, "names": np.asarray(direct)}
    if isinstance(out, Path):
        np.savez(out / "scores.npz", **scores)
    else:
        out["scores"] = scores
    if verbose:
        print("Logits", logits.shape, digest(logits), flush=True)

    cases, conditional = [], {}
    for graph in graphs:
        menu = graph.menu
        actions, totals = evaluate(graph, ticks)
        arrays = graph.packed()
        arrays["actions"] = actions
        if isinstance(out, Path):
            np.savez(out / (menu.key + ".npz"), **arrays)
        else:
            out[menu.key] = {**arrays, **graph.details()}
        cases.append((menu, totals))
        conditional[menu.key] = {
            "multiplicity": menu.multiplicity,
            "n": menu.n,
            "states": actions.shape[1],
            "edges": sum(len(layer.parent) for layer in graph.layers),
            "sha256": {k: digest(v) for k, v in arrays.items()},
            "totals": dict(zip(names, map(text_values, totals), strict=True)),
        }
        if verbose:
            print(menu.key, actions.shape, "oracle", totals[0][0], flush=True)
    report = {
        "training_sha256": hashlib.sha256(TRAINING.read_bytes()).hexdigest(),
        "weights_sha256": pins,
        "features_sha256": digest(bank),
        "logits_sha256": digest(logits),
        "ticks_sha256": digest(ticks),
        "order": names,
        "fields": list(MEASURES),
        "conditional": conditional,
        "combined": summarize(names, cases),
    }
    proof = json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if isinstance(out, Path):
        (out / "replication.json").write_text(proof)
    if verbose:
        print("Independent report", hashlib.sha256(proof.encode()).hexdigest(), flush=True)
        print(json.dumps(report["combined"]["distance"]["primary"], indent=2))
    return report
