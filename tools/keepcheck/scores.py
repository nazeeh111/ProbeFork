"""Generate or verify a private cache of re-evaluated score decisions.

This step reads public tables and fitted parameters only. No path, certificate,
reward or best-test record is used to build the policy graph. Run from the
source distribution, with a fresh destination for independent reproduction.

    python -B -m tools.keepcheck.scores work/new-keep-scores

Only reuse a cache you generated yourself. Resumption validates provenance
and structure. The final audit checks the actions against all saved paths.
"""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from tools import check_contexts as decoder

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SEEDS = (101, 113, 127, 139, 151, 163, 179, 191, 211, 223, 239, 251)
FAMILIES = ("smol", "smol_init", "smol_standard", "smol_ordinary", "smol_summary")
NEURAL = [f"{a}:{s}" for s in SEEDS for a in FAMILIES]
SIMPLE = ["entropy", "classes", "ec2", "last"]
POLICIES = SIMPLE + NEURAL
# Number of systems, full test count.
COHORTS = {
    "optics": (320, 7),
    "stress-circuit": (128, 7),
    "stress-optics": (80, 8),
    "repoptics": (192, 7),
}
FULL = (1 << 16) - 1


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def signature(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def collect_inputs():
    files = [
        ROOT / "tools/check_contexts.py",
        Path(__file__).resolve(),
        RESULTS / "models/smol-bank.npz",
        *(RESULTS / "datasets" / f"{c}.jsonl.gz" for c in COHORTS),
        *(
            RESULTS / "weights" / f"{a}-{s}.safetensors"
            for s in SEEDS
            for a in FAMILIES
            if a != "smol_init"
        ),
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def catalog(cohort):
    systems, m = COHORTS[cohort]
    with gzip.open(RESULTS / "datasets" / (cohort + ".jsonl.gz")) as f:
        rows = [json.loads(line) for line in f]
    require(len(rows) == systems, f"bad system count {cohort}")
    for i, r in enumerate(rows):
        require(
            r["id"] == f"{cohort}-{i:05d}" and (r["n"], r["m"]) == (16, m - 1),
            f"wrong catalog entry {cohort} {i}",
        )
        for arm in ("left", "right"):
            cols = r["columns"][arm]
            require(
                len(cols) == m and all(type(c) is int and 0 < c < FULL for c in cols),
                f"bad columns {r['id']} {arm}",
            )
        require(
            sum(x != y for x, y in zip(r["columns"]["left"], r["columns"]["right"], strict=True))
            == 1,
            f"wrong pair {r['id']}",
        )
    return rows


def fitted():
    decoder.load_numeric(True)
    torch = decoder.torch
    bankpath = RESULTS / "models/smol-bank.npz"
    require(digest(bankpath) == decoder.BANK_HASH, "changed activation bank")
    with np.load(bankpath, allow_pickle=False) as f:
        bank = {k: f[k] for k in ("gate", "base", "norm")}
    models = []
    for s in SEEDS:
        for a in FAMILIES:
            model = decoder.actor(s, bank)
            if a != "smol_init":
                path = RESULTS / "weights" / f"{a}-{s}.safetensors"
                cfg, state = decoder.load_weights(path, bank)
                require(
                    cfg["seed"] == s and cfg["mode"] == a and cfg["steps"] == 384,
                    f"wrong learned model {a}-{s}",
                )
                model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            models.append((model.eval(), a == "smol_summary"))
    return models


def graph(columns, horizon):
    """Only informative tests and no previously consumed budget for constants."""
    frontier = [(i, FULL) for i in range(len(columns))]
    for h in range(horizon, 0, -1):
        todo, more = [], set()
        for i, live in frontier:
            children = {live & c for c in columns[i] if 0 < live & c < live}
            if children:
                todo.append((i, h, live))
                if h > 1:
                    more.update((i, child) for x in children for child in (x, live ^ x))
        if todo:
            yield np.asarray(todo, dtype=np.int32)
        frontier = sorted(more)


def regenerate(states, columns, models):
    # Match the arithmetic layout. Each inference uses its entire action list.
    # State order is deterministic within a 64-apparatus block of the study.
    torch = decoder.torch
    chunks = []
    with torch.no_grad():
        for group in states:
            for lo in range(0, len(group), 1024):
                tasks = group[lo : lo + 1024]
                h = int(tasks[0, 1])
                obs = np.asarray([columns[int(i)] for i in tasks[:, 0]], dtype=np.uint32)
                live = tasks[:, 2].astype(np.uint32)
                raw, allowed = decoder.inputs(obs, live, h)
                restricted = raw.clone()
                restricted[:, :, 20:32] = 0
                acts = []
                for net, short in models:
                    out = decoder.logits(net, restricted if short else raw, allowed)
                    choice = out.argmax(1).numpy()
                    require(allowed[np.arange(len(tasks)), choice].all(), "masked inference")
                    acts.append(choice.astype(np.int8))
                chunks.append(np.stack(acts, axis=1))
    return np.concatenate(chunks)


def inventory():
    for cohort, (n, _) in COHORTS.items():
        for h in (3, 4):
            for arm in ("left", "right"):
                name = f"{cohort}-{h}-{arm}"
                for offset in range(0, n, 64):
                    yield cohort, h, arm, offset, f"{name}-{offset:03d}.npz"


def load_chunk(path, fingerprint, columns, horizon):
    states = np.concatenate(list(graph(columns, horizon)))
    with np.load(path, allow_pickle=False) as f:
        require(sorted(f.files) == ["actions", "source", "states"], f"unexpected cache at {path}")
        require(f["source"].item() == fingerprint, "replay input drift, start in a fresh folder")
        require(np.array_equal(states, f["states"]), f"state drift at {path}")
        acts = f["actions"]
    require(acts.shape == (len(states), len(NEURAL)) and acts.dtype == np.int8, "action dimensions")
    require((acts >= 0).all() and (acts < len(columns[0])).all(), "action identifiers")
    return states, acts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    inputs = collect_inputs()
    fingerprint = signature(inputs)
    models = fitted()
    panels = {cohort: catalog(cohort) for cohort in COHORTS}
    total = 0
    for cohort, h, side, offset, name in inventory():
        start = process_time()
        path = root / name
        columns = [row["columns"][side] for row in panels[cohort][offset : offset + 64]]
        fresh = not path.exists()
        if fresh:
            states = list(graph(columns, h))
            choice = regenerate(states, columns, models)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f, states=np.concatenate(states), actions=choice, source=np.array(fingerprint)
                )
            tmp.replace(path)
        _, actions = load_chunk(path, fingerprint, columns, h)
        total += actions.size
        print(
            name,
            actions.size,
            "scored" if fresh else "reused",
            round(process_time() - start, 2),
            "CPU seconds",
            flush=True,
        )
    require(inputs == collect_inputs(), "input changed during scoring")
    print("Checked", total, "neural decisions under input digest", fingerprint)


if __name__ == "__main__":
    main()
