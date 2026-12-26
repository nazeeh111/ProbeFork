"""Compare independently calculated matrices, choices, priorities and fitted inputs."""

from collections import Counter
import json
from math import prod
from zipfile import ZipFile

import numpy as np

from . import PROTOCOL, ROOT, digest, require
from .inference import VIEWS
from .population import compare_prior, load
from .run import actions, scores_file

ORDER = ("random", "entropy", "last", "rollout", "witness", "fixed", "analytic", "shared")


def check_array(tag, value, expected, dtype=None):
    if dtype is not None:
        require(value.dtype == np.dtype(dtype), tag, "wrong element type", str(value.dtype))
    require(value.shape == expected.shape, tag, "wrong shape", value.shape, expected.shape)
    if not np.array_equal(value, expected):
        bad = int(np.argmax(value != expected))
        pos = tuple(map(int, np.unravel_index(bad, value.shape)))
        raise ValueError(tag, "incorrect value", pos, str(value[pos]), str(expected[pos]))
    return value.size


def roster(container, names):
    require(sorted(container.files) == sorted(names), "extra or missing array", container.files)


def read_records(buffer, code, shape):
    fmt = np.lib.format
    version = fmt.read_magic(buffer)
    require(version in ((1, 0), (2, 0)), "unsupported npy header")
    parser = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    actual, fortran, dtype = parser(buffer)
    require(dtype == np.uint8 and not fortran and actual == shape, "action archive layout")
    size = prod(shape[1:])
    for i, target in enumerate(code):
        data = buffer.read(size)
        require(len(data) == size, "incomplete policy", i)
        trace = np.frombuffer(data, np.uint8).reshape(shape[1:])
        check_array(f"priorities[{i}]", trace, target)
    require(not buffer.read(1), "trailing action bytes")


def agreements(n, h):
    def same(x):
        return (x[::2] == x[1::2]).reshape(len(x) // 2, -1).all(axis=-1)

    joint = same(h)
    marginal = same(h.sum(axis=4)) & same(h.sum(axis=2))
    total = same(h.sum(axis=(2, 4))) & same(n)
    return np.stack((joint, marginal, total))


def equivalent_openings(n, h):
    """Column flips can expose additional Marginal observation collisions."""
    same = agreements(n, h)
    left, right = h[::2].sum(axis=-1), h[1::2].sum(axis=-1)
    stable = (left == right).all(axis=(2, 3))
    reverse = (left == right[:, :, ::-1]).all(axis=(2, 3))
    possible = (stable | reverse).all(axis=1)
    m = n.shape[1]
    j, b, a, c = np.indices(n.shape[1:])
    for pair in np.flatnonzero(possible & ~same[1]):
        for s in range(1, 1 << m):
            flip = (s >> np.arange(m)) & 1
            if not np.where(flip, reverse[pair], stable[pair]).all():
                continue
            pos = j, b ^ flip[j], a, c ^ flip[a]
            if np.array_equal(n[2 * pair], n[2 * pair + 1][pos]):
                same[1, pair] = True
                break
    return same


def public_masks(bits, scratch):
    """Recount legal sites and certificate multiplicity directly from indicators."""
    read = bits.astype(np.int16)
    indicator = np.stack((1 - read, read), axis=-1)
    singles = indicator.sum(axis=1)
    pairs = np.einsum("dijb,diac->djbac", indicator, indicator)
    high = np.einsum("dijb,diac,dik->djback", indicator, indicator, read)
    low = pairs[..., None] - high
    check_array("n", scratch["n"], pairs)
    check_array("high", scratch["high"], high)
    legal = ((singles > 0).all(axis=-1), (pairs > 0).all(axis=-1), (low > 0) & (high > 0))
    total = active = 0
    for i, actions_here in enumerate(legal, start=1):
        packed = np.packbits(actions_here, axis=-1, bitorder="little")[..., 0]
        key = f"masks{i}"
        total += check_array(key, scratch[key], packed, np.uint8)
        active += int((packed != 0).sum())
    hits = (high == 1).astype(np.int16) + (low == 1)
    for j in range(bits.shape[2]):
        hits[:, j, :, j] = 0
        hits[:, j, :, :, :, j] = 0
        hits[:, :, :, j, :, j] = 0
    check_array("h", scratch["h"], hits.sum(axis=-1))
    return {"legal_masks": total, "nonempty_masks": active}


def compare_group(folder, source, group):
    n = int(group)
    path = folder / f"deploy/{n}.npz"
    actions_file = np.load(source / actions(n), mmap_mode="r", allow_pickle=False)
    with np.load(source / scores_file(n), allow_pickle=False) as check:
        actors = check["actors"]
        ordered = [f"{model}:{v}" for model in actors for v in VIEWS] + list(ORDER)
        mine = check["names"].tolist()
        index = [mine.index(name) for name in ordered]
        require(sorted(index) == list(range(len(ordered))), "incomplete method roster")
        words = check["words"]
        m = check["forced"].shape[1]
        bits = (words[..., None] >> np.arange(m)) & 1
        with np.load(path, allow_pickle=False) as saved:
            wanted = {
                "ids": (check["ids"], np.int32),
                "weights": (check["weights"], np.int64),
                "bits": (bits, np.uint8),
                "names": (np.array(ordered), None),
                "h": (check["h"], np.int16),
                "n": (check["n"], np.int16),
                "q": (check["forced"], np.int64),
                "tests": (check["cost"], np.int64),
                # 256 is the archive representation of a unit of reward.
                "optional": (256 * check["forced"] - check["optional"], np.int64),
                "batch": (256 * check["fixed_forced"] - check["fixed_charges"], np.int64),
                "same": (agreements(check["n"], check["h"]), bool),
            }
            roster(saved, [*wanted, "actions"])
            for field, (data, kind) in wanted.items():
                check_array(field, saved[field], data, kind)
        with ZipFile(path) as archive, archive.open("actions.npy") as buffer:
            read_records(buffer, (actions_file[k] for k in index), actions_file.shape)
        with np.load(folder / f"scores/{n}.npz", allow_pickle=False) as saved:
            roster(saved, ("networks", "views", "first", "second", "end", "fmax", "smax", "emax"))
            check_array("networks", saved["networks"], actors)
            check_array("views", saved["views"], np.array(VIEWS))
            aliases = equivalent_openings(check["n"], check["h"])
            logits = sets = 0
            for name, field in (
                ("first", "q1"),
                ("second", "q2"),
                ("end", "q3"),
                ("fmax", "first"),
                ("smax", "second"),
                ("emax", "third"),
            ):
                data = check[field]
                if name in ("first", "fmax"):
                    data = data.reshape(len(actors), 3, *data.shape[1:])
                    for i, common in enumerate(aliases):
                        require(
                            np.array_equal(data[:, i, ::2][:, common], data[:, i, 1::2][:, common]),
                            "different opening on equal evidence",
                            name,
                            n,
                            VIEWS[i],
                        )
                if name.endswith("max"):
                    sets += check_array(name, saved[name], data, np.uint8)
                else:
                    logits += check_array(name, saved[name], data, np.int32)
        return {
            **public_masks(bits, check),
            "logits": logits,
            "tie_sets": sets,
            "marginal_equal_after_flips": int(aliases[1].sum()),
            "permutations_per_arm": actions_file.shape[2],
            "trees": int(actions_file.size // 3),
            "response_entries": int(bits.size),
            "first_values": check["forced"].size,
        }


def compare_inputs(folder, header):
    report = json.loads((folder / "evaluation.json").read_bytes())
    require(report["protocol"] == PROTOCOL, "evaluation protocol")
    require(report["pilot"] == header["pilot"] and report["pairs"] == 32, "evaluation setup")
    require(report["steps"] == (8 if header["pilot"] else 512), "update count")
    require(report["weights"] == header["fits"], "evaluated weights")
    scripts = ROOT / "experiments/binding"
    for key, wanted in (
        ("training", ["data.py", "policy.py", "train.py"]),
        ("evaluation", ["evaluate.py", "play.cpp", "scoring.py"]),
    ):
        require(report[key] == {k: digest(scripts / k) for k in wanted}, "different producer", key)
    for name in header["populations"]:
        timing = json.loads((folder / f"time/{name}.json").read_bytes())
        require(
            set(timing)
            == {"projection_and_features", "exact_and_references", "network", "priority_trees"},
            "timing labels",
        )
        require(
            all(type(v) in (float, int) and 0 < v < float("inf") for v in timing.values()),
            "invalid timing",
        )
    files = [
        f"{k}/{n}.{ext}"
        for n in header["populations"]
        for k, ext in (("time", "json"), ("deploy", "npz"), ("scores", "npz"))
    ]
    require(report["results"] == {k: digest(folder / k) for k in files}, "deployment digests")


def compare_export(folder, header):
    """Verify the standard-library policy's parameters against the first Joint seed."""
    path = ROOT / "probefork/data/binding.json"
    record = json.loads(path.read_bytes())
    params = record.pop("parameters")
    require(
        record
        == dict(
            format="probefork-binding-v1",
            seed=23101,
            mode="joint",
            source=header["fits"]["joint:23101"],
            protocol=PROTOCOL,
        ),
        "deployment export metadata",
    )
    total = 0
    with np.load(folder / "fit/joint-23101.npz", allow_pickle=False) as fit:
        roster(fit, params)
        for k, array in params.items():
            total += check_array(k, np.asarray(array), fit[k], np.float64)
    require(total == 540, "exported parameter count")
    return {"parameters": total, "sha256": digest(path)}


def compare_deployments(folder, source, header):
    compare_inputs(folder, header)
    result = {}
    totals = Counter()
    for key in sorted(header["populations"], key=int):
        row = compare_group(folder, source, key)
        require(row["trees"] == header["populations"][key]["deployments"], "priority totals")
        totals.update({k: v for k, v in row.items() if k != "permutations_per_arm"})
        result[key] = row
    if not header["pilot"]:
        for m in (5, 6, 7):
            pairs = load(m)
            recovered = np.zeros((len(pairs), 2, m), np.int64)
            for k, description in header["populations"].items():
                if description["width"] == m:
                    with np.load(source / scores_file(k), allow_pickle=False) as z:
                        recovered[z["ids"]] = z["forced"].reshape(-1, 2, m)
            compare_prior(pairs, recovered)
    summary = dict(counts=result, totals=dict(totals))
    if not header["pilot"]:
        summary["public_export"] = compare_export(folder, header)
    return summary
