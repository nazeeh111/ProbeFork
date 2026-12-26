"""Compare independently regenerated arrays and differentiate every first update."""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from tools.bindingfit import PROJECTION, require
from tools.bindingfit.literal import objective
from tools.bindingfit.net import cpu, create
from tools.bindingfit.optimizer import arrays, compare, manifest
from tools.bindingfit.records import encode, verify_inputs
from tools.bindingfit.streams import pins

from . import MODES, PLAN, POOLS, SEEDS, pool
from .adjoint import network
from .optimizer import prepare, refit, schedule
from .records import SOURCES, check_design, read_record


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def manual_check(initial, table, words, stream, method, trace):
    """Compare 540 entries, then assess whether dropping routing would be detected."""
    scores, backward = network(initial, table, pool(method))
    mode = "joint" if method in POOLS else method
    result = objective(words, scores, mode, stream[1][0].repeat(2), stream[2][0])
    gradient, routing = backward(result.gradient)
    norm, actual = gradient.checked(initial)
    target = trace["gradient_0"]
    for k, want in (("reward", result.wins), ("loss", result.loss), ("norm", norm)):
        require(np.allclose(want, trace[k][0], atol=2.e-12, rtol=0), "first step", method, k)
    require(np.allclose(actual, target, atol=2.e-12, rtol=0), "manual gradient", method)
    if result.actions is not None:
        require(np.array_equal(result.actions, trace["tests"][0]), "first actions", method)
        require(np.array_equal(result.multiplier, trace["multiplier"][0]), "first credit", method)
    detached = gradient.vector(initial)-routing.vector(initial)
    detached *= min(1.0, 1.0/(np.linalg.norm(detached) + 1.e-6))
    would_fail = not np.allclose(target, detached, atol=2.e-12, rtol=0)
    if pool(method) in ("mean", "eligible", "max"):
        require(not would_fail, "unexpected priority gradient", method)
    return would_fail


def counts():
    return {"wins": 0, "purchases": 0, "stops": [0, 0, 0]}


def verify(folder, *, cache=None, pilot=False, quick=False):
    cpu()
    seeds = (233,) if pilot else SEEDS
    steps = 8 if pilot else 512
    check_design(folder, seeds, pilot)
    weights, words, data, geometry = prepare()
    visits = np.zeros((len(weights), 16), dtype=np.int64)
    ties = np.zeros(5, dtype=np.int64)
    clipping = {m: [] for m in MODES}
    detachment = {m: 0 for m in MODES}
    sampled = {m: counts() for m in MODES if m not in POOLS}
    ledger = {}

    for seed in seeds:
        stream = schedule(seed, weights)
        start = arrays(create(seed))
        verify_inputs(folder, seed, start, stream)
        np.add.at(visits, (stream[0], stream[1]), 1)
        selected = np.repeat(2*stream[0][0], 2)
        selected[1::2] += 1
        batch = data.batch(selected)
        record = {"stream": fingerprint(pins(stream)), "initial": fingerprint(manifest(start))}
        for method in MODES:
            generated = None
            if not quick:
                generated = refit(seed, method, words, data, stream, cache)
            state, trace, observed = read_record(folder, seed, method, words, stream, start)
            detachment[method] += int(
                manual_check(start, batch, words[selected], stream, method, trace)
            )
            if observed:
                group = sampled[method]
                for key in ("wins", "purchases"):
                    group[key] += observed[key]
                for k, n in enumerate(observed["stops"]):
                    group["stops"][k] += n
            for i in np.flatnonzero(trace["norm"] + 1.e-6 > 1):
                clipping[method].append([seed, int(i)])
            archived = {"fit": manifest(state), "training": manifest(trace)}
            if generated is not None:
                for k, summary in archived.items():
                    compare(summary, generated[k], f"{method}-{seed} {k}")
                if method == "max":
                    ties += np.array(generated["maximum_counts"], dtype=np.int64)
            record[method] = fingerprint(archived)
        require(record["mean"] == record["eligible"], "uniform fits differ", seed)
        ledger[str(seed)] = record
        print(f"Checked all seven conditions for {seed}", file=sys.stderr, flush=True)

    menus = len(seeds)*steps*64
    require(int(visits.sum())*2 == menus, "schedule size")
    for outcome in sampled.values():
        require(sum(outcome["stops"]) == menus, "episode count")
        require(sum(i*n for i, n in enumerate(outcome["stops"], 1)) == outcome["purchases"],
                "cost tally")
        require(sum(outcome["stops"][:2]) <= outcome["wins"] <= menus, "terminal count")
    report = {
        "protocol": PLAN, "census": PROJECTION, "scripts": SOURCES,
        "training_geometry": geometry, "all_other_tests_split_after_opening": True,
        "identical_mean_and_eligible_fits": len(seeds),
        "fits": len(seeds)*len(MODES), "updates": len(seeds)*len(MODES)*steps,
        "sampled_episodes": menus*len(sampled), "integrated_menus": menus*len(POOLS),
        "pair_draws": int(visits.sum()),
        "distinct_representatives": int(np.count_nonzero(visits.sum(1))),
        "distinct_representative_name_combinations": int(np.count_nonzero(visits)),
        "initial_parameter_derivatives": 540*len(seeds)*len(MODES),
        "first_gradients_rejecting_detachment": detachment,
        "clipped_seed_and_step_index": clipping, "sampled": sampled, "seeds": ledger,
    }
    if not quick:
        require(ties[0] == 0 and int(ties.sum()) == menus*5*2*12, "maximum tally")
        report["max_pool_multiplicity"] = ties.tolist()
    return report
