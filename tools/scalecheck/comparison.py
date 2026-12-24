"""Read the release evidence only after all independent results have been calculated."""

import hashlib
from contextlib import nullcontext
from fractions import Fraction
from math import lcm

import numpy as np

from . import ROOT, TRAINING, WEIGHTS, require
from .bridge import verify_handoff
from .graph import build
from .records import verify_records
from .recursion import DEN, MEASURES, policy_order
from .tables import menus

REFERENCE = ROOT / "results/scale"


def _array(archive, key, digest):
    a = archive[key]
    require(hashlib.sha256(a.tobytes()).hexdigest() == digest, f"independent {key} changed")
    return a


def _equal(key, a, b, names=None):
    require(a.shape == b.shape and a.dtype == b.dtype, f"{key} has a different shape or dtype")
    raw, other = a.tobytes(), b.tobytes()
    if raw == other:
        return
    mismatch = np.frombuffer(raw, np.uint8) != np.frombuffer(other, np.uint8)
    index = np.unravel_index(mismatch.argmax() // a.itemsize, a.shape)
    label = names[index[0]] if names else ""
    raise ValueError(f"{key} {label} first difference at {index}: {a[index]} vs {b[index]}")


def _weights(report):
    require(
        hashlib.sha256(TRAINING.read_bytes()).hexdigest() == report["training_sha256"],
        "training roster changed",
    )
    pins = report["weights_sha256"]
    require(len(pins) == 120, "incomplete weight inventory")
    for name, pin in pins.items():
        path = WEIGHTS / name
        require(path.parent == WEIGHTS and path.suffix == ".safetensors", "weight path")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, f"{name} changed")


def _archive(out, name):
    if isinstance(out, dict):
        return nullcontext(out[name])
    return np.load(out / (name + ".npz"), allow_pickle=False)


def _graphs(out, report, root, bank):
    states = nonzero = tied = 0
    names = report["order"]
    directory = root / "graphs"
    expected = {f"{name}.npz" for name in report["conditional"]}
    require({path.name for path in directory.glob("*.npz")} == expected, "graph inventory")
    lookup = {row.tobytes(): i for i, row in enumerate(bank)}
    for menu in menus():
        name = menu.key
        info = report["conditional"][name]
        with (
            _archive(out, name) as own,
            np.load(directory / (name + ".npz"), allow_pickle=False) as other,
        ):
            require(
                set(other.files)
                == {
                    "columns",
                    "live",
                    "size",
                    "h",
                    "children",
                    "features",
                    "names",
                    "actions",
                    "totals",
                    "unit",
                    "metrics",
                    "optimal",
                    "cost",
                },
                f"{name} unexpected graph fields",
            )
            # Saved runs store the four mask arrays. Derive the remaining
            # structure from the independently reconstructed menu when needed.
            details = own if isinstance(out, dict) else build(menu, lookup).details()
            for key in ("columns", "live", "h", "actions"):
                a = _array(own, key, info["sha256"][key])
                _equal(f"{name}.{key}", a, other[key], names if key == "actions" else None)
                if key == "actions":
                    nonzero += int(np.count_nonzero(a))
                    tied += int(np.count_nonzero(a & (a - 1)))
            for key in ("children", "features", "size", "optimal", "cost"):
                _equal(f"{name}.{key}", details[key], other[key])
            _equal(f"{name}.names", np.asarray(names), other["names"])
            _equal(f"{name}.metrics", np.asarray(MEASURES), other["metrics"])
            _equal(f"{name}.unit", np.asarray(DEN[-1], dtype=np.int64), other["unit"])
            values = [[Fraction(x) * DEN[-1] for x in info["totals"][label]] for label in names]
            require(all(x.denominator == 1 for v in values for x in v), "tie denominator")
            _equal(f"{name}.totals", np.asarray(values, dtype=np.int64), other["totals"], names)
            states += info["states"]
    require(len(lookup) == len(bank), "unseen feature in saved graph")
    return {
        "states": states,
        "policy_state_entries": states * len(names),
        "nonterminal_choices": nonzero,
        "multiple_maximizers": tied,
    }


def _own_scores(out, report):
    with _archive(out, "scores") as scores:
        features = _array(scores, "features", report["features_sha256"])
        logits = _array(scores, "logits", report["logits_sha256"])
        ticks = _array(scores, "ticks", report["ticks_sha256"])
        names = scores["names"].tolist()
    require(policy_order(names) == report["order"], "independent policy labels")
    # The product of a binary32 mantissa and 100000 fits in binary64.
    # At exact half units also check with rational arithmetic.
    shifted = logits.astype(np.float64) * 100000
    halves = (shifted % 1) == 0.5
    require(np.all(np.abs(shifted - ticks) <= 0.5), "nearest integer unit")
    for x, y in zip(logits[halves], ticks[halves], strict=True):
        require(round(Fraction(float(x)) * 100000) == int(y), "round-to-even mismatch")
    return features, logits, ticks, names, int(halves.sum())


def _intervals(report):
    # Independent order statistics using a single exact unit for each vector.
    draws = np.random.default_rng(689147).integers(0, 12, (50000, 12))
    endpoints = {}
    for control, data in report["combined"]["distance"]["primary"].items():
        values = [Fraction(s) for s in data["per_seed"]]
        scale = lcm(*(v.denominator for v in values))
        ticks = [int(v * scale) for v in values]
        require(len(values) == 12 and max(map(abs, ticks)) * 12 < 2**63, "bootstrap range")
        sample = np.sort(np.asarray(ticks, dtype=np.int64)[draws].sum(axis=1))
        bounds = []
        for p, actual in zip((1, 79), data["interval"], strict=True):
            i, r = divmod((len(draws) - 1) * p, 80)
            exact = Fraction((80 - r) * int(sample[i]) + r * int(sample[i + 1]), 80 * 12 * scale)
            require(abs(float(exact) - actual) < 1e-15, "bootstrap interpolation")
            bounds.append(str(exact))
        endpoints[control] = bounds
    return endpoints


def compare(out, report, root=REFERENCE):
    _weights(report)
    features, logits, _, names, half = _own_scores(out, report)
    with np.load(root / "scores.npz", allow_pickle=False) as scores:
        require(set(scores.files) == {"bank", "logits", "names"}, "score fields")
        _equal("bank", features, scores["bank"])
        _equal("logits", logits, scores["logits"], names)
        _equal("direct labels", np.asarray(names), scores["names"])
    _intervals(report)
    tables = verify_records(root, report, len(features))
    rows = verify_handoff()
    print(
        f"Verified {len(names)} direct models, {half} exact rounding ties, "
        f"{rows:,} name mappings and {sum(tables.values()):,} CSV records.",
        flush=True,
    )
    counts = _graphs(out, report, root, features)
    print(
        f"Matched all graph arrays across {counts['states']:,} states "
        f"and {counts['policy_state_entries']:,} policy-state entries."
    )
    print(
        f"Among {counts['nonterminal_choices']:,} choices, "
        f"{counts['multiple_maximizers']:,} had multiple maximizers."
    )
