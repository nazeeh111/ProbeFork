"""Run every pilot step manually after drawing the initial tensors in PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import METHODS, SAMPLED, require
from .actor import cpu, initialize
from .circuits import training
from .derivative import evaluate, evidence, heads
from .geometry import geometry
from .optimizer import arrays
from .records import check_record, draw_check, roster
from .streams import schedule


def numpy_fit(initial, method, data, stream, trace, final):
    params = {k: v.copy() for k, v in initial.items()}
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    baseline = 0.5
    errors = {}

    def compare(key, x, y, tol):
        error = float(np.max(np.abs(x-y)))
        require(error <= tol, method, key, error)
        errors[key] = max(errors.get(key, 0.), error)

    for t, panel in enumerate(data):
        logits, reverse = heads(params, panel)
        loss = evaluate(logits, panel, method, stream[1][t], stream[2][t], baseline)
        gradient = reverse(loss.derivatives)
        compare("loss", loss.loss, trace["loss"][t], 2.e-12)
        compare("rewards", loss.rewards, trace["rewards"][t], 2.e-12)
        if method in SAMPLED:
            compare("actions", loss.actions, trace["actions"][t], 0)
            compare("multiplier", loss.multiplier, trace["multiplier"][t], 0)
            compare("baseline", baseline, trace["baseline"][t], 0)
            baseline = 0.95*baseline + 0.05*loss.rewards.mean()
        vector = np.concatenate([gradient[k].ravel() for k in params])
        norm = float(np.linalg.norm(vector))
        clip = min(1., 1./(norm+1.e-6))
        compare("norm", norm, trace["norm"][t], 2.e-12)
        if t == 0 or t == len(data)-1:
            expected = trace["first" if t == 0 else "last"]
            compare("gradient", clip*vector, expected, 2.e-12)
        for k, value in params.items():
            g = clip*gradient[k]
            first[k] = 0.9*first[k] + 0.1*g
            second[k] = 0.999*second[k] + 0.001*g*g
            m = first[k]/(1-0.9**(t+1))
            v = second[k]/(1-0.999**(t+1))
            value -= 0.005*m/(np.sqrt(v)+1.e-8)
    for k, weight in params.items():
        compare("parameters", weight, final[k], 1.e-9)
    return errors


def check(pilot):
    cpu()
    roster(pilot, [257])
    pairs, _ = training()
    words = geometry(pairs[:64]).words
    stream = schedule(257)
    draw_check(pilot, 257, stream)
    initial = arrays(initialize(257))
    data = {mode: [evidence(words[ids], mode) for ids in stream[0]] for mode in (False, True)}
    results = {}
    for method in METHODS:
        final, trace, _ = check_record(pilot, 257, method, words, stream, initial)
        results[method] = numpy_fit(initial, method, data[method == "masked"], stream, trace, final)
    return {"maximum_absolute_errors": results, "pilot": 257, "total_updates": 8*len(METHODS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.pilot), indent=2, sort_keys=True))
