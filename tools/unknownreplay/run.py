"""Rebuild all policy decisions and records in a separate directory."""

from hashlib import sha256
import json
import sys
import numpy as np

from . import CLASSICAL, COHORTS, PROTOCOL, digest, encode, require
from .evidence import account
from .grid import Grid, LAYERS, greedy, maximizers, trees
from .inputs import inventory, parameters, systems
from .pricing import references
from .statistics import Resamples, assess


def same_observations(g, sets):
    """Check decision agreement for every pair of equal surviving world sets."""
    duplicate = 0
    for sl in LAYERS:
        ids = g.live[:, sl]
        order = np.argsort(ids, axis=1)
        equal = np.diff(np.take_along_axis(ids, order, axis=1), axis=1) == 0
        both = np.take_along_axis(sets[:, :, sl], order[None], axis=2)
        require(
            not np.any((both[:, :, 1:] != both[:, :, :-1]) & equal[None]),
            "policy sees history beyond public state",
        )
        duplicate += int(equal.sum())
    return duplicate


def indistinguishable(g, sets, agents):
    """Compare every matching neural observation across systems in this cohort.

    Keep test identities in the key, sort the two possible answers and
    ignore features for unavailable actions. At each fixed horizon equal
    keys require identical maximizing sets, before priority tie-breaking.
    """
    from .grid import NEXT

    masked = np.array([name.startswith(("masked-", "initial_masked-")) for name in agents])
    counts = {}
    for flag in (False, True):
        v = g.child_features[int(flag)]
        _, codes = np.unique(v, axis=0, return_inverse=True)
        codes = codes.reshape(-1)[g.codes].astype(np.int32)
        duplicate = 0
        subset = sets[masked == flag]
        for sl in LAYERS:
            features = np.sort(codes[:, NEXT[sl]], axis=-1)
            features[~g.legal[:, sl]] = -1
            matrix = features.reshape(-1, 14)
            unique, which, back = np.unique(matrix, axis=0, return_index=True, return_inverse=True)
            a = subset[:, :, sl].reshape(len(subset), -1)
            require(
                np.array_equal(a[:, which][:, back.ravel()], a),
                "unequal policies on matching inputs",
            )
            duplicate += len(matrix) - len(unique)
        counts["masked" if flag else "aligned"] = duplicate
    return counts


def reconstruct(tag, agents, priority):
    ids, columns = systems(tag)
    g = Grid(columns)
    order = np.array([priority.permutation(7) for _ in ids], np.int8)
    masks = maximizers(g, agents)
    duplicates = same_observations(g, masks)
    learned = trees(greedy(masks, order))
    opt, baseline = references(g, order)
    labels = np.asarray([*CLASSICAL, *agents])
    moves = np.concatenate((baseline, learned))
    trace, units = account(g, moves, opt)
    records = dict(
        ids=ids,
        columns=columns,
        priority=order,
        roster=labels,
        actions=moves,
        maximizers=masks,
        **trace,
    )
    desc = {
        "systems": len(ids),
        "policies": len(labels),
        "learned": len(agents),
        "world_paths": int(trace["live"].size),
        "tie_masks": int(masks.size),
        "duplicates_within_horizons": duplicates,
        "duplicate_inputs": indistinguishable(g, masks, agents),
        "active_public_states": int(g.legal.any(axis=-1).sum()),
        "action_sha256": sha256(moves.tobytes()).hexdigest(),
        "mask_sha256": sha256(masks.tobytes()).hexdigest(),
        "evidence_sha256": sha256(trace["live"].tobytes()).hexdigest(),
        "units_sha256": sha256(units.tobytes()).hexdigest(),
    }
    return records, opt, units, desc


def receipt_piece(counts, metrics):
    chosen = (
        "initial",
        "initial_masked",
        "specimen",
        "assisted",
        "joint",
        "masked",
        "own",
        "informed",
        "partner",
        "rollout",
        "specimen_opt",
    )
    fields = ("specimen", "assisted", "joint", "spent", "yield_per_test")
    values = metrics["summary"]
    return dict(
        counts=counts,
        prices=metrics["optima"],
        streams=metrics["streams"],
        primary=[row for row in metrics["effects"] if row["primary"]],
        policies={name: {k: values[name][k] for k in fields} for name in chosen},
        specimen_assumptions={
            k: values["specimen"][k] for k in ("assumed_claim", "unsupported", "false_name")
        },
    )


def create(folder, target, *, pilot):
    seeds, reports = inventory(folder, pilot)
    agents = parameters(folder, seeds)
    priority = np.random.default_rng(250151)
    bootstrap = Resamples(pilot)
    target.mkdir(parents=True, exist_ok=False)
    records = {}
    files = {}
    for key in ("pilot",) if pilot else COHORTS:
        print("Reconstructing", key, file=sys.stderr, flush=True)
        public, opt, units, counts = reconstruct(key, agents, priority)
        table = assess(key, seeds, units, opt, bootstrap)
        records[key] = receipt_piece(counts, table)
        for prefix, values in (("worlds", public), ("prices", opt)):
            path = target / f"{prefix}-{key}.npz"
            with path.open("xb") as out:
                np.savez_compressed(out, **values)
            files[path.name] = digest(path)
        path = target / f"metrics-{key}.json"
        path.write_bytes(encode(table))
        files[path.name] = digest(path)
    header = dict(protocol=PROTOCOL, pilot=pilot, reports=reports, cohorts=records)
    (target / "index.json").write_bytes(encode(dict(summary=header, files=files)))
    return header


def validate(folder, target, *, pilot):
    seeds, reports = inventory(folder, pilot)
    index = json.loads((target / "index.json").read_bytes())
    header = index["summary"]
    expected = ("pilot",) if pilot else COHORTS
    require(
        header["pilot"] == pilot
        and header["protocol"] == PROTOCOL
        and header["reports"] == reports
        and set(header["cohorts"]) == set(expected),
        "different reconstruction",
    )
    files = {
        f"{tag}-{key}.{ext}"
        for key in expected
        for tag, ext in (("worlds", "npz"), ("prices", "npz"), ("metrics", "json"))
    }
    require(set(index["files"]) == files, "incomplete reconstruction")
    for name, h in index["files"].items():
        require(digest(target / name) == h, "scratch digest", name)
    return header, seeds
