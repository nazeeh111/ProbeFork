"""Reconstruct the exploratory fits on training circuits only.

This is the pilot procedure, including its older full-feature representation
and natural tie order. It never reads fitted test scores or test apparatuses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import catalog
from experiments.merge import load, write_npz
from experiments.unknown import evaluate as deployment, train as training
from experiments.unknown.data import require, sha
from experiments.unknown.model import children, draws, encode, normalized
from probefork import LeafRule
from .generate import DATA
from .train import PLACED, examples


@dataclass(frozen=True)
class Pilot:
    seed: int
    source: str = "natural"
    gain: float = 0.
    scale: float = 1.
    depth: int = 3
    mass: bool = True

    @property
    def name(self):
        if not self.gain:
            return f"{self.seed}-{self.depth}-{int(self.mass)}"
        family = "small" if self.scale < 1 else "scalar"
        return f"{family}-{self.seed}-{self.gain}-{self.source}"


def pilots():
    for depth, weighted in ((3, True), (2, True), (1, True), (3, False)):
        for seed in (178, 199):
            yield Pilot(seed, depth=depth, mass=weighted)
    for gain, scale in ((4., 1.), (8., 1.), (4., .05)):
        for seed in (178, 199, 203):
            for source in ("natural", "switch", "own"):
                if source != "own" or scale < 1:
                    yield Pilot(seed, source, gain, scale)


class Scalar(torch.nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.gain = gain
        self.f = torch.nn.Linear(2, 1, dtype=torch.float64)

    def forward(self, data):
        size = data[..., 0]*32
        repeated = size-data[..., 2]*32
        denom = size.clamp_min(1)
        value = torch.stack((1/denom, 2*repeated/denom), dim=-1)
        return 3*torch.tanh(self.gain*self.f(value))


def actor(pilot):
    if not pilot.gain:
        return training.make(pilot.seed)[:1]
    torch.manual_seed(pilot.seed)
    model = torch.nn.ModuleList([Scalar(pilot.gain)])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(pilot.scale)
    return model


def score(model, batch, *, pilot):
    leaf = tuple(model[0](x).squeeze(-1)*(32*x[..., 0] if pilot.mass else x[..., 0] > 0)
                 for x in batch.features)
    q = [children(u, d) for d, u in enumerate(leaf)]
    for level in range(1, pilot.depth):
        for d in range(3-level):
            values, active = normalized(q[d+1], batch.legal[d+1])
            best = torch.where(active, values.amax(-1), leaf[d])
            q[d] = children(best, d)
    return tuple(q)


def diagnostic(model, columns, bank, predict):
    # The original pilots used ascending test index to break deployment ties.
    with patch.object(deployment, "scores", predict):
        choices = deployment.maximizers(model, bank)
    priority = np.tile(np.arange(7), (len(columns), 1))
    tree = deployment.deploy(choices[None], priority)
    replay = deployment.traces(tree, columns)
    return dict(wins=int(replay["specimen"].sum()), purchases=int(replay["spent"].sum()),
                worlds=int(replay["specimen"].size))


def reproduce(folder, *, refit, check):
    torch.set_num_threads(1)
    rows = list(catalog.records(DATA/"train.jsonl.gz"))
    require(catalog.digest(rows) == PLACED, "training cohort changed")
    plain, paired = training.columns(), examples(rows)
    data = dict(natural=plain, switch=paired, partial=plain[:896], reserve=plain[896:])
    banks = {k: encode(v) for k, v in data.items()}
    summary = {}
    for pilot in pilots():
        path = folder/(pilot.name+".npz")
        if check:
            require(path.is_file(), "missing development fit", path)
        key = ("partial" if not pilot.gain else
               "switch" if pilot.source == "switch" else "natural")
        model = actor(pilot)
        predict = partial(score, pilot=pilot)
        steps = 320 if pilot.scale < 1 else 384
        if refit or not path.exists():
            mode = "own" if pilot.source == "own" else "specimen"
            with patch.object(training, "scores", predict):
                history = training.learn(model, banks[key], mode,
                                         draws(pilot.seed, steps, len(data[key])))
            write_npz(path, **training.parameters(model), **history)
        archive = load(path)
        model.load_state_dict({k: torch.from_numpy(archive[k]) for k in model.state_dict()})
        require(len(archive["loss"]) == steps, "pilot length")
        record = dict(sha256=sha(path), updates=steps, trained_on=key,
                      reward_last_24=float(archive["rewards"][-24:].mean()))
        if pilot.gain:
            rule = LeafRule.from_weights(*(p.item() for x in model.parameters()
                                           for p in x.flatten()))
            record["sign_cap"] = rule.limit()
        else:
            record["reserve"] = diagnostic(model, data["reserve"], banks["reserve"], predict)
        record["pair_training"] = diagnostic(model, paired, banks["switch"], predict)
        summary[pilot.name] = record
        print(pilot.name, record["pair_training"]["wins"], "of 32768", flush=True)
    require(len(summary) == 29, "missing pilots")
    path = folder/"diagnostics.json"
    if check:
        require(summary == json.loads(path.read_bytes()), "development summary changed")
    else:
        training.record(path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true", help="require all original files")
    parser.add_argument("--refit", action="store_true", help="compare every training array")
    args = parser.parse_args()
    reproduce(args.folder, refit=args.refit, check=args.check)
