"""Reconstruct decisions from public supports and model tensors in a fresh directory."""

from dataclasses import fields
from fractions import Fraction
from hashlib import sha256
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np

from . import PROTOCOL, SEEDS, digest, pin, require
from .baselines import fixed_choices, outcomes
from .geometry import batches_by_size
from .inference import MODES, VIEWS, materialize, read_model
from .metrics import across_sizes, contrasts, scores
from .population import SIZES, load, orbit_check
from .trees import Replay

CLASSICAL = ("random", "entropy", "last", "witness", "analytic", "shared", "rollout", "fixed")
SPLITS = (*SIZES[5], *SIZES[6], 38)


def actors(folder: Path, *, pilot=False):
    """Validate all checkpoints before any scored evaluation, even in an interrupted replay."""
    seeds = (233,) if pilot else SEEDS
    archive = {}
    bank = {}
    expected = {f"{mode}-{seed}.npz" for mode in MODES for seed in seeds}
    require({p.name for p in (folder / "fit").glob("*.npz")} == expected, "fit inventory")
    for seed in seeds:
        for mode in MODES:
            p, fingerprint = read_model(folder, mode, seed)
            key = f"{mode}:{seed}"
            bank[key] = p
            archive[key] = fingerprint
            if mode == "initial":
                continue
            report = json.loads((folder / f"reports/{mode}-{seed}.json").read_bytes())
            cfg = report["config"]
            require(
                report["fit"] == fingerprint
                and report["initial"] == archive[f"initial:{seed}"]
                and cfg["mode"] == mode
                and cfg["seed"] == seed
                and cfg["protocol"] == PROTOCOL
                and cfg["steps"] == (8 if pilot else 512),
                "fit fingerprint",
                key,
            )
    return bank, archive


def rounded(x):
    values = x * 1_000_000
    require(np.isfinite(values).all() and (np.abs(values) < 2**52).all(), "logit range")
    return np.rint(values).astype(np.int64)


def encode(obj):
    # Stable JSON representation of integer numerators and exact ratios.
    return (json.dumps(obj, default=str, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def actions(n):
    return f"trials-{n}.npy"


def scores_file(n):
    return f"choices-{n}.npz"


def reconstruct(out, group, bank):
    n, m, d = group.n, group.m, group.arms
    require(not any(k.endswith(":233") for k in bank) or n == 16, "pilot outside training")
    engine = Replay(group)
    description = group.summary()
    openings, later = materialize(group)
    entries = [*CLASSICAL, *(f"{k}:{view}" for k in bank for view in VIEWS)]
    rows = {}
    destination = out / actions(n)
    replay = np.lib.format.open_memmap(
        destination,
        mode="w+",
        dtype=np.uint8,
        shape=(len(entries), d, factorial(m), 3),
    )

    def emit(label, table):
        i = len(rows)
        require(label == entries[i], "scheduling discrepancy")
        replay[i] = table[..., :3]
        rows[label] = scores(group, table)

    for name, trace in outcomes(engine):
        emit({"oracle": "analytic", "entropy_last": "last"}.get(name, name), trace)
    for method, reference in (("analytic", "free"), ("shared", "shared"), ("fixed", "fixed")):
        baseline = Fraction(description["bounds"][reference], description["bounds"]["denominator"])
        require(rows[method]["success"] == baseline, "baseline differs from optimum", method)

    # Store all tie sets. A lookup table represents the scores of final tests.
    fw, fc = fixed_choices(engine)
    arrays = {
        "first": np.empty((len(bank) * 3, d), dtype=np.uint8),
        "second": np.empty((len(bank), d, m, 2), dtype=np.uint8),
        "third": np.empty((len(bank), d, m, 2, m, 2), dtype=np.uint8),
        "q1": np.empty((len(bank) * 3, d, m), dtype=np.int64),
        "q2": np.empty((len(bank), d, m, 2, m), dtype=np.int64),
        "q3": np.empty((len(bank), n + 1, n + 1), dtype=np.int64),
        "fixed_forced": fw,
        "fixed_charges": fc,
        "masks1": engine.legal[0],
        "masks2": engine.legal[1],
        "masks3": engine.legal[2].swapaxes(2, 3),
        "names": np.array(entries),
        "actors": np.array(list(bank)),
        "ids": group.ids,
        "weights": group.weights,
        "words": group.words,
        "forced": group.forced,
        "cost": group.cost,
        "optional": group.optional,
        "n": group.count.swapaxes(2, 3),
        "h": group.h.swapaxes(2, 3),
        "high": group.ones.swapaxes(2, 3),
    }
    for i, (key, tensors) in enumerate(bank.items()):
        second, final, middle_score, final_score = later.predict(tensors)
        arrays["second"][i] = second
        arrays["third"][i] = final.swapaxes(2, 3)
        arrays["q2"][i] = rounded(middle_score)
        arrays["q3"][i] = rounded(final_score)
        for j, view in enumerate(VIEWS):
            first, opening_logits = openings[view].predict(tensors)
            arrays["first"][3 * i + j] = first
            arrays["q1"][3 * i + j] = rounded(opening_logits)
            if view == "total":
                require(
                    np.array_equal(opening_logits[::2], opening_logits[1::2])
                    and np.array_equal(first[::2], first[1::2]),
                    "unlinked decision mismatch",
                    key,
                )
            emit(key + ":" + view, engine.replay(first, second, final))
            if view == "total":
                stats = rows[key + ":" + view]
                require(stats["switch"] == 0 and stats["both"] == 0, "shared switch")
                require(
                    stats["success"] <= stats["opening"] <= rows["shared"]["success"],
                    "unlinked ceiling",
                    key,
                )
    require(len(rows) == len(entries), "incomplete deployments")
    replay.flush()
    with (out / scores_file(n)).open("xb") as f:
        np.savez_compressed(f, **arrays)
    description.update(
        deployments=len(entries) * d * factorial(m),
        queries=len(entries) * d * factorial(m) * n,
        action_digest=digest(destination),
        chooser_digest=sha256(
            b"".join(arrays[k].tobytes() for k in ("first", "second", "third"))
        ).hexdigest(),
    )
    return rows, description


def create(folder, out, *, pilot=False):
    """Run before accessing producer decisions, logits or aggregate results."""
    pin()
    bank, archive = actors(folder, pilot=pilot)
    out.mkdir(exist_ok=False, parents=True)
    estimates = {}
    details = {}
    files = {}
    orbits = {}
    for m in (5,) if pilot else (7, 6, 5):
        if m != 7 and not pilot:
            orbits[str(m)] = orbit_check(load(m))
        for group in batches_by_size(m, prior=False):
            n = group.n
            if pilot and n != 16:
                continue
            if pilot:
                group = type(group)(
                    *(
                        getattr(group, f.name)[: 12 if f.name in ("ids", "weights") else 24]
                        for f in fields(group)
                    )
                )
            print("Independent decisions", n, file=sys.stderr, flush=True)
            estimates[n], details[str(n)] = reconstruct(out, group, bank)
            files[actions(n)] = details[str(n)]["action_digest"]
            files[scores_file(n)] = digest(out / scores_file(n))
            if pilot:
                break
    population = {n: details[str(n)]["population"] for n in estimates}
    intervals = {}
    if not pilot:
        estimates["six"] = across_sizes(estimates, population, SIZES[6])
        estimates["heldout"] = across_sizes(estimates, population, (12, 14, 18, 20))
        intervals = contrasts(estimates["six"])
    summary = {
        "protocol": PROTOCOL,
        "fits": archive,
        "populations": details,
        "orbits": orbits,
        "planned": intervals,
        "pilot": pilot,
    }
    (out / "rates.json").write_bytes(encode({str(k): v for k, v in estimates.items()}))
    files["rates.json"] = digest(out / "rates.json")
    (out / "index.json").write_bytes(encode({"summary": summary, "files": files}))
    return summary


def validate(folder, source, *, pilot=False):
    pin()
    _, archive = actors(folder, pilot=pilot)
    index = json.loads((source / "index.json").read_bytes())
    header = index["summary"]
    require(
        header["protocol"] == PROTOCOL and header["pilot"] == pilot and header["fits"] == archive,
        "replay source mismatch",
    )
    sizes = (16,) if pilot else SPLITS
    wanted = {"rates.json", *(actions(n) for n in sizes), *(scores_file(n) for n in sizes)}
    require(set(index["files"]) == wanted, "incomplete replay")
    for k, v in index["files"].items():
        require(digest(source / k) == v, "corrupt replay", k)
    return header
