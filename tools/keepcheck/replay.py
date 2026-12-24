"""Exact proof by attainable sets, applied to five policies and all 16 archives.

Independent of the study and package modules. The C++ program has no access
to the recorded policy paths or solve counts. On each input it returns a
canonical outcome and every test for each possible hidden row.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import os
import subprocess

import numpy as np

from .scores import (
    COHORTS,
    FULL,
    POLICIES,
    RESULTS,
    SEEDS,
    catalog,
    digest,
    graph,
    load_chunk,
    require,
)

PORTFOLIOS = ["step_classical", *(f"step_hybrid:{s}" for s in SEEDS)]
ROLLOUTS = ["step_" + p for p in POLICIES] + PORTFOLIOS
N = 16
K = len(POLICIES)
OLD = K + len(ROLLOUTS)
NEW = ("safe", "keep", "total")
TRIALS = OLD + K * len(NEW)
REGIONS = dict(
    base=slice(0, K),
    step=slice(K, K * 2),
    **{tag: slice(OLD + i * K, OLD + (i + 1) * K) for i, tag in enumerate(NEW)},
)
KINDS = ["impossible", "costly", "optional", "mandatory"]
PRICE = ["status", "depth", "solve_loss", "miss_loss"]
SOURCES = ("lookahead/paths", "retention/paths", "paths", "coverage/data")
HERE = Path(__file__).resolve().parent


def equal(got, expected, where):
    a, b = np.asarray(got), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"{where} shape {a.shape} != {b.shape}")
    if not np.array_equal(a, b):
        ix = tuple(map(int, np.argwhere(a != b)[0]))
        raise ValueError(f"{where} mismatch at {ix}: {a[ix]} vs {b[ix]}")


def compile_search(executable):
    src = HERE / "enumerate.cpp"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-pedantic",
            "-Werror",
            str(src),
            "-o",
            str(executable),
        ],
        check=True,
    )


def run_search(executable, columns, slots, h, states, choices):
    p, m = len(columns), len(columns[0])
    values = [np.array([p, m, h], dtype=np.int32)]
    for j in range(p):
        at = states[:, 0] == j
        values.append(np.asarray([slots[j], *columns[j], int(at.sum())], dtype=np.int32))
        values.append(np.column_stack([states[at, 1:], choices[at]]).astype(np.int32).ravel())
    raw = subprocess.run(
        [str(executable)],
        input=np.concatenate(values).tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    data = np.frombuffer(raw, dtype=np.int32)
    fields = defaultdict(list)
    offset = 0

    def take(*shape):
        nonlocal offset
        n = int(np.prod(shape))
        offset += n
        return data[offset - n : offset].reshape(shape)

    masks = []
    for _ in range(p):
        count = int(take(1)[0])
        require(0 < count <= 65536, "set count")
        fields["never"].append(take(1)[0])
        fields["nodes"].append(take(h))
        fields["cell"].append(take(N))
        full = take(m + 1, 2)
        fields["q"].append(full[:, 0])
        fields["cost"].append(full[:, 1])
        fields["upper"].append(take(m))
        fields["lower"].append(take(len(ROLLOUTS), m))
        prices = take(N, 4)
        for i, k in enumerate(PRICE):
            fields[k].append(prices[:, i])
        rec = take(TRIALS, 1 + N * h + N + N)
        fields["wins"].append(rec[:, 0])
        fields["traces"].append(rec[:, 1 : 1 + N * h].reshape(TRIALS, N, h))
        fields["live"].append(rec[:, -2 * N : -N])
        fields["first"].append(rec[:, -N:])
        masks.append(take(count))
    require(offset == len(data), "extra C++ output")
    return {
        k: np.stack(v, axis=1 if k in ("lower", "wins", "traces", "live", "first") else 0)
        for k, v in fields.items()
    }, masks


def read(path):
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), f"duplicate key {path}")
        return {k: f[k] for k in f}


def archived(cohort, h, arm):
    data = {}
    name = f"{cohort}-{h}-{arm}"
    file = name + ".npz"
    for label, source in zip(("look", "ret", "main", "row"), SOURCES, strict=True):
        if label in ("main", "row") and cohort == "repoptics":
            continue
        data[label] = read(RESULTS / source / file)
    return data


def validate_header(data, cohort, h, arm, rows):
    k = f"{cohort}-{h}-{arm}"
    ids = [row["id"] for row in rows]
    menu = [row["columns"][arm] for row in rows]
    slot = [row["family"]["slot"] for row in rows]
    for name, archive in data.items():
        equal(archive["ids"], ids, k + " " + name + " ids")
        if name in ("look", "main"):
            equal(archive["columns"], menu, k + " " + name + " columns")
            equal(archive["slot"], slot, k + " " + name + " slots")
    look = data["look"]
    equal(look["names"], POLICIES + ROLLOUTS, k + " lookahead order")
    equal(look["rollouts"], ROLLOUTS, k + " rollout order")
    ret = data["ret"]
    require(sorted(ret) == sorted(("names", "ids", "source", "base_wins", *NEW)), k + " fields")
    equal(ret["names"], POLICIES, k + " retention order")
    require(ret["source"].item() == digest(RESULTS / SOURCES[0] / (k + ".npz")), k + " lineage")
    n = COHORTS[cohort][0]
    for key in NEW:
        require(ret[key].shape == (K, n, N, h) and ret[key].dtype == np.int8, k + " " + key)
    require(
        ret["base_wins"].shape == (K, n) and ret["base_wins"].dtype == np.uint32, k + " root sets"
    )
    if "main" in data:
        main, price = data["main"], data["row"]
        equal(price["names"], main["names"], k + " main/price order")
        equal(price["states"], KINDS, k + " categories")
        require(len(set(main["names"])) == len(main["names"]) == 158, k + " main names")
        require(
            all(n in main["names"] for n in POLICIES if n != "last"), k + " missing direct selector"
        )
    return menu, slot


def check_chunk(data, solutions, offset, label):
    old, new = data["look"], data["ret"]
    stop = offset + len(solutions["cell"])
    take = slice(offset, stop)
    for key in ("q", "cost", "cell", "never", "upper"):
        equal(solutions[key], old[key][take], label + " " + key)
    equal(solutions["lower"], old["lower"][:, take], label + " continuation counts")
    for key in ("traces", "live"):
        equal(solutions[key][:OLD], old[key][:, take], label + " prior " + key)
    equal(solutions["wins"][:K], new["base_wins"][:, take], label + " incumbent masks")
    for key in NEW:
        equal(solutions["traces"][REGIONS[key]], new[key][:, take], label + " " + key + " paths")
    if "main" in data:
        raw, price = data["main"], data["row"]
        for key in ("q", "cost", "cell", "never"):
            equal(solutions[key], raw[key][take], label + " main " + key)
        for key in PRICE:
            equal(solutions[key], price[key][take], label + " price " + key)
        prior = [(i, p) for i, p in enumerate(POLICIES) if p != "last"] + [(K, "rollout")]
        ref = [list(raw["names"]).index(p) for _, p in prior]
        for key in ("traces", "live", "first"):
            other = price if key == "first" else raw
            equal(
                solutions[key][[i for i, _ in prior]], other[key][ref, take], label + " main " + key
            )


def record_paths(data):
    """Normalize the retention and prior deployment arrays for rescoring."""
    look = data["look"]
    new = data["ret"]
    paths = {
        "base": look["traces"][:K],
        "step": look["traces"][K : 2 * K],
        **{k: new[k] for k in NEW},
    }
    return paths


def independent_wins(columns, paths):
    """Use survivor identities, not a label from the experiment.

    Enumerate for each hidden row all hypotheses whose answer words agree
    on the purchased tests. Accumulate a compact mask and check
    nonanticipation for every prefix, including stops.
    """
    cols = np.asarray(columns, dtype=np.uint32)
    p, m = cols.shape
    row = np.arange(N, dtype=np.uint32)
    yes = np.where((cols[:, :, None] >> row) & 1, cols[:, :, None], FULL ^ cols[:, :, None])
    truth = np.bitwise_and.reduce(yes, axis=1)
    stage = np.arange(p)[:, None]
    outcomes = {}
    turns = {}
    for key, x in paths.items():
        require(x.shape[:3] == (K, p, N) and x.dtype == np.int8, "invalid trace")
        legal = np.full((K, p, N), FULL, dtype=np.uint32)
        ended = np.zeros_like(legal, dtype=bool)
        for step in x.transpose(3, 0, 1, 2):
            # Read the same action at the first row in this live cell.
            leader = (legal & -legal).astype(np.float64)
            idx = np.log2(leader).astype(np.int16)
            equal(step, np.take_along_axis(step, idx, axis=-1), key + " policy sees hidden row")
            bought = step >= 0
            require(
                (step >= -1).all() and (step < m).all() and not (ended & bought).any(),
                "illegal action",
            )
            after = legal & yes[stage, step, row]
            require(not ((after == legal) & bought).any(), "purchase does not split")
            require(not ((legal != truth) & ~bought).any(), "premature stop")
            legal = np.where(bought, after, legal)
            ended |= ~bought
        require(((legal & truth) == truth).all(), "eliminated an indistinguishable case")
        outcomes[key] = np.sum((legal == truth).astype(np.uint32) << row, axis=-1, dtype=np.uint32)
        turns[key] = (x != -1).sum(axis=(-1, -2))
    return outcomes, turns


def input_digests():
    result = {}
    for cohort in COHORTS:
        for h in (3, 4):
            for side in ("left", "right"):
                for d in SOURCES[:2] if cohort == "repoptics" else SOURCES:
                    p = RESULTS / d / f"{cohort}-{h}-{side}.npz"
                    result[p.relative_to(RESULTS).as_posix()] = digest(p)
    return result


def panel(executable, cache, fingerprint, cohort, h, side, *, first_chunk=False):
    rows = catalog(cohort)
    inputs = archived(cohort, h, side)
    menu, slot = validate_header(inputs, cohort, h, side, rows)
    name = f"{cohort}-{h}-{side}"
    nodes = np.zeros(h, dtype=np.int64)
    outcomes, turns = independent_wins(menu, record_paths(inputs))
    pieces = []
    for offset in range(0, len(rows), 64):
        stem = f"{name}-{offset:03d}"
        cols = menu[offset : offset + 64]
        if isinstance(cache, dict):
            idx = np.concatenate(list(graph(cols, h)))
            actions = cache[stem]
            require(
                actions.dtype == np.int8 and actions.shape == (len(idx), K - 4),
                "published score shape",
            )
        else:
            idx, actions = load_chunk(cache / (stem + ".npz"), fingerprint, cols, h)
        solution, families = run_search(
            executable, cols, slot[offset : offset + 64], h, idx, actions
        )
        nodes += solution["nodes"].sum(axis=0)
        check_chunk(inputs, solution, offset, stem)
        for role, region in REGIONS.items():
            equal(
                solution["wins"][region],
                outcomes[role][:, offset : offset + 64],
                name + " " + role + " wins",
            )
        pieces.append((offset, solution, families))
        if first_chunk:
            break
    if not first_chunk:
        equal(nodes, inputs["look"]["nodes"], name + " graph")
    return outcomes, turns, nodes, pieces
