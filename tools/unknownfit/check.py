"""Check the training artifacts, first-update arithmetic and reconstructed optimizer records."""

from __future__ import annotations

import sys

import numpy as np

from . import EXACT, METHODS, PLAN, SAMPLED, SEEDS, TRAIN, require
from .actor import cpu, initialize
from .circuits import identity
from .derivative import evidence, verify_first
from .optimizer import arrays, compare, manifest, prepare, refit
from .records import SOURCES, check_record, draw_check, roster
from .streams import draw_arrays, schedule


def public_check(reference, actual):
    for field, layers in (("features", reference.features), ("legal", reference.valid),
                          ("masses", reference.outcomes)):
        for i, (a, b) in enumerate(zip(layers, getattr(actual, field), strict=True)):
            require(np.array_equal(a, b.numpy()), "public history", field, i)


def aggregate(records, summary):
    for k, item in summary.items():
        if isinstance(item, list):
            if k not in records:
                records[k] = [0]*len(item)
            records[k] = [x+y for x, y in zip(records[k], item, strict=True)]
        else:
            records[k] = records.get(k, 0) + item


def verify(folder, *, pilot=False, cache=None, quick=False):
    cpu()
    seeds = (257,) if pilot else SEEDS
    steps = 8 if pilot else 384
    roster(folder, seeds)
    apparatus, table, banks = prepare(pilot)
    seen = np.zeros((len(table.words), 16), dtype=np.int64)
    tally = {k: {} for k in SAMPLED}
    clipping = {k: [] for k in METHODS}
    summaries = {}
    for seed in seeds:
        stream = schedule(seed)
        draw_check(folder, seed, stream)
        np.add.at(seen, (stream[0], stream[1]), 1)
        params = arrays(initialize(seed))
        control = {
            "initial": identity(manifest(params)),
            "draws": identity(manifest(draw_arrays(stream))),
        }
        ids = stream[0][0]
        public = [evidence(table.words[ids], masked) for masked in (False, True)]
        for manual, bank in zip(public, banks, strict=True):
            public_check(manual, bank.select(ids))
        for method in METHODS:
            reconstructed = None if quick else refit(seed, method, banks, stream, cache)
            theta, trace, summary = check_record(folder, seed, method, table.words, stream, params)
            verify_first(params, public[int(method == "masked")], method,
                         stream[1][0], stream[2][0], trace)
            if method in SAMPLED:
                aggregate(tally[method], summary)
            for step in np.flatnonzero(trace["norm"] + 1.e-6 > 1):
                clipping[method].append([seed, int(step)])
            logged = {"fit": manifest(theta), "training": manifest(trace)}
            if reconstructed is not None:
                for block, saved in logged.items():
                    compare(saved, reconstructed[block], f"{method}-{seed} {block}")
            control[method] = identity(logged)
        summaries[str(seed)] = control
        print(f"Checked all seven training records for seed {seed}", file=sys.stderr, flush=True)
    draws = len(seeds)*steps*32
    require(seen.sum() == draws, "draw count")
    for method, counts in tally.items():
        require(sum(counts["stop_at"]) == draws*2 and not counts["stop_at"][0], "episode total")
        require(sum(i*n for i, n in enumerate(counts["stop_at"])) == counts["purchases"],
                "purchase count")
        pay = 2 if method == "informed" else 4
        outcomes = counts["specimen_assisted_joint"]
        require(sum(outcomes) == 2*draws and outcomes[4:6] == [0, 0], "score table")
        require(sum(n for j, n in enumerate(outcomes) if j & pay) == counts["wins"],
                "criterion tally")
    return {
        "study": PLAN, "training_data": TRAIN, "producer": SOURCES,
        "circuit_reconstruction": apparatus, "draws": draws,
        "distinct_systems": int(np.count_nonzero(seen.sum(1))),
        "distinct_system_specimen_combinations": int(np.count_nonzero(seen)),
        "fits": len(seeds)*len(METHODS), "updates": len(seeds)*len(METHODS)*steps,
        "integrated_systems": draws*len(EXACT), "sampled_episodes": 2*draws*len(SAMPLED),
        "first_update_derivatives": len(seeds)*len(METHODS)*720,
        "clipping_seed_step": clipping, "sampled": tally, "seeds": summaries,
    }
