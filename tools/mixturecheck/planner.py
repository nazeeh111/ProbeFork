"""Cross-check the public planner against the all-histories rolling calculation."""

from __future__ import annotations

import gc

from probefork import Mixture, MixturePlanner

from . import ARMS, check
from .dynamic import full
from .policy import MODES


def stored(v):
    return [v.solved, -v.neg_cost]


def large(rule):
    expanded = full(32, 16, rule)
    base = full(32, 16, rule, base=True)
    result = {
        **{k: expanded[k] for k in MODES},
        "base": base["base"],
        "rows": expanded["rows"],
        "cells": [expanded["states"], base["states"]],
    }
    roots = {}
    for index, arm in enumerate(ARMS):
        model = Mixture(34, arm, 16, rule == "union")
        planner = MixturePlanner(model)
        check(model.n == result["rows"], "large population")
        check(planner.maximum(35) == result[arm][0], "compressed count", rule, arm)
        check(stored(planner.value(35)) == result[arm], "optimum", rule, arm)
        values = planner.q(35)
        check(set(values) == set(range(model.m)), "missing forced action")
        for j, v in values.items():
            key = str(j) if j < 5 else ("e" if j == model.e else "tag")
            expected = base["forced"][key] if arm == "base" else expanded["forced"][key][index]
            check(stored(v) == expected, "forced action", rule, arm, j)
        roots[arm] = [j for j, v in values.items() if stored(v) == result[arm]]
        # Release a cached bound method before starting another arm.
        del planner
        gc.collect()
    result["best_openings"] = roots
    return result
