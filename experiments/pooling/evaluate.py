"""Evaluate every order of tie priorities in independently reproducible parts."""

from __future__ import annotations

import argparse
from functools import cache
from gzip import decompress
import json
from pathlib import Path
from time import process_time

import numpy as np
import torch

from probefork import Panel, Table
from probefork.profiles import _seven_records

from experiments.binding.data import Population, digest, population, project, require
from experiments.binding.evaluate import rounded
from experiments.binding.policy import encode
from experiments.binding.scoring import BASELINES, Game, build, tied
from experiments.binding.train import save_json
from experiments.merge import load, write_npz

from .model import MODES, POOLS, SWAPS, make, native
from .population import DEST, ROOT, START, digest as checksum
from .train import HERE, PROTOCOL, check_fit, design

PANELS = ROOT / "results/pooling/data"
CHUNKS = tuple([f"paired-{i:02d}" for i in range(12)] +
               [f"{domain}-{i:02d}" for domain in START for i in range(4)] +
               [f"named-{n}" for n in (26, 28, 30, 32, 34)])
PUBLIC = {
    "paired": "2a6e6577e82554bde80d686cbf60c0f6bbea3d33a73ff27c4c3b0a26d2f3ab74",
    "circuit": "4a011d50fb2c7ad508f48a4b95a34284a4113bd4e3282971fa822152443e2995",
    "optics": "2448f02581815cc242067a7fafa38bba7fe5969161a043602a84e50ea7f08a0b",
}


def data_hashes(folder):
    raw = json.loads((folder / "source.json").read_bytes())
    for key, h in PUBLIC.items():
        if key == "paired":
            p, ref = DEST, raw["pairs"]["records"]
        else:
            p, ref = folder / f"{key}.jsonl.gz", raw[key]["decoded"]
        require(checksum(decompress(p.read_bytes())) == ref == h, "different population", key)
    return dict(**PUBLIC, source=digest(folder / "source.json"))


@cache
def singles(folder, name):
    panels = []
    for i, line in enumerate(decompress((folder / f"{name}.jsonl.gz").read_bytes()).splitlines()):
        item = json.loads(line)
        panel = Panel.from_dict(item["panel"])
        t = panel.compile()
        require(item["seed"] == START[name]+i and item["width"] == t.m == 7 and t.n == 16 and
                item["mode"] == ("structure" if i % 2 else "mechanism") and
                t.columns == tuple(item["columns"]["random"]), "single instrument", name, i)
        panels.append(t.rows())
    require(len(panels) == 128, "single-panel count")
    return panels


def cases(chunk, folder=PANELS):
    if chunk == "pilot":
        pop = population(16)
        return Population(pop.ids[:8], pop.weights[:8], pop.bits[:16])
    require(chunk in CHUNKS, "unknown chunk")
    kind, index = chunk.split("-")
    part = int(index)
    if kind == "named":
        return population(part)
    if kind == "paired":
        ids = np.arange(16*part, 16*(part+1), dtype=np.int32)
        array = []
        for i in ids:
            col = _seven_records()[i][5:]
            array.extend([Table(34, (*col[:-3], x)).rows() for x in col[-3:-1]])
    else:
        ids = np.arange(32*part, 32*(part+1), dtype=np.int32)
        array = singles(folder, kind)[32*part:32*(part+1)]
    return Population(ids, np.ones(len(ids), np.int64), np.array(array, np.uint8))


def roster(seeds):
    out = []
    for s in seeds:
        out.extend(f"initial:{s}:{view}" for view in POOLS)
        out.extend(f"{m}:{s}:{native(m)}" for m in MODES)
        out.extend(f"{m}:{s}:{view}" for m, view in SWAPS)
    return out


def reference_names(chunk):
    kind = chunk.split("-")[0]
    if kind in START:
        return BASELINES[:-1]
    if kind == "paired":
        return (*BASELINES, "changed", "other")
    return BASELINES


def networks(folder, pilot=False):
    meta = design(pilot)
    require(meta == json.loads((folder / "design.json").read_bytes()), "training sources")
    policies = {}
    weights = {}
    for seed in meta["seeds"]:
        for m in ("initial", *MODES):
            if m != "initial":
                check_fit(folder, seed, m)
            net = make(seed, "mean" if m == "initial" else native(m))
            path = folder / f"fit/{m}-{seed}.npz"
            state = {n: torch.from_numpy(v) for n, v in load(path).items()}
            for key, param in net.state_dict().items():
                val = state[key]
                require(val.shape == param.shape and val.dtype == torch.float64
                        and torch.isfinite(val).all(), "parameters", path, key)
                if m == "initial":
                    require(torch.equal(param, val), "bad initialization")
            net.load_state_dict(state, strict=True)
            policies[m, str(seed)] = net.eval()
            weights[path.name] = digest(path)
    return policies, weights, roster(meta["seeds"])


def references(game, chunk):
    classical = game.classical()
    if chunk.startswith("paired-"):
        # Every stored pair has a recoverable slot. Use only public
        # response data to find it, then optimize from the second action.
        ids = []
        for arm in game.bits:
            found = []
            for j in range(game.m):
                n = int(arm[:, j].sum())
                if min(n, game.n-n) != 16:
                    continue
                x = np.delete(arm, j, axis=1)
                _, freq = np.unique(x, axis=0, return_counts=True)
                if int((freq == 1).sum()) == 6:
                    found.append(j)
            require(found == [game.m-1], "changed position not recovered")
            ids.append(found[0])
        matches = np.arange(game.m)[None, :] == np.array(ids)[:, None]
        for name, allowed in (("changed", matches), ("other", ~matches)):
            mask = tied(game.forced, game.legal[0] & allowed)
            classical[name] = game.run(game.picks[mask], tied(game.penultimate, game.legal[1]),
                                       tied(game.hits, game.legal[2]))
    return {k: classical[k] for k in reference_names(chunk)}


@torch.no_grad()
def evaluate(game, models, actors, classic):
    """Store quantized first logits, every maximizing set, and priority outcomes."""
    x = encode(game.counts, "joint")
    n, d, m, p = len(actors), game.d, game.m, game.p
    first = np.empty((n, d, m), np.int32)
    fmax = np.empty((n, d), np.uint8)
    smax = np.empty((n, d, m, 2), np.uint8)
    emax = np.empty((n, d, m, 2, m, 2), np.uint8)
    paths = np.empty((n + len(classic), d, p, 3), np.uint8)
    for i, key in enumerate(actors):
        mode, seed, pool = key.split(":")
        model = models[mode, seed]
        middle, end = model.later_logits(x)
        start = model.root_logits(x.root, middle, pool)
        first[i] = rounded(start)
        fmax[i] = tied(first[i], game.legal[0])
        smax[i] = tied(rounded(middle), game.legal[1])
        emax[i] = tied(rounded(end), game.legal[2])
        paths[i] = game.run(game.picks[fmax[i]], smax[i], emax[i])
    for k, values in enumerate(classic.values(), n):
        paths[k] = values
    return dict(names=np.array([*actors, *classic]), actions=paths,
                first=first, fmax=fmax, smax=smax, emax=emax)


def archive(folder, key, pop, models, actors, lib, check):
    path = folder / f"deploy/{key}.npz"
    timing = folder / f"time/{key}.json"
    require(not check or (path.exists() and timing.exists()), "missing archive", key)
    start = process_time()
    game = Game(pop, project(pop.bits), lib)
    game.compare()
    classic = references(game, key)
    mid = process_time()
    predictions = evaluate(game, models, actors, classic)
    end = process_time()
    if not timing.exists():
        save_json(timing, dict(oracle_and_controls=mid-start, policies=end-mid))
    times = json.loads(timing.read_bytes())
    require(set(times) == {"oracle_and_controls", "policies"} and min(times.values()) > 0,
            "timing record")
    write_npz(path, ids=pop.ids, weights=pop.weights, bits=pop.bits,
              q=game.q, tests=game.cost, optional=game.optional, batch=game.batch, **predictions)
    print("checked" if check else "saved", key, predictions["actions"].size//3,
          "policies x arms x priorities", round(end-start, 3), "CPU s before archiving", flush=True)
    return {f"deploy/{key}.npz": digest(path), f"time/{key}.json": digest(timing)}


def run(folder, panels=PANELS, *, check=False, pilot=False, chunks=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    population_info = {} if pilot else data_hashes(panels)
    wanted = ("pilot",) if pilot else CHUNKS
    todo = tuple(chunks) if chunks else wanted
    require(set(todo) <= set(wanted) and len(set(todo)) == len(todo), "chunk selection")
    models, weights, actors = networks(folder, pilot)
    lib = build()
    out = folder / "evaluation.json"
    summary = dict(protocol=PROTOCOL, pilot=pilot, design=digest(folder / "design.json"),
                   inputs=population_info, weights=weights, results={},
                   evaluation={str(p.relative_to(ROOT)): digest(p) for p in (
                       HERE / "evaluate.py", HERE / "population.py",
                       HERE.parent / "binding/evaluate.py", HERE.parent / "binding/play.cpp",
                       HERE.parent / "binding/scoring.py")})
    previous = json.loads(out.read_bytes()) if check else None
    for key in todo:
        run_hashes = archive(folder, key, cases(key, panels), models, actors, lib, check)
        summary["results"].update(run_hashes)
    if set(todo) == set(wanted):
        if check:
            require(previous == summary, "deployment metadata")
        else:
            save_json(out, summary)
    elif check:
        require(all(previous["results"][name] == h for name, h in summary["results"].items()),
                "altered recordings")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--panels", type=Path, default=PANELS)
    cmd.add_argument("--check", action="store_true")
    cmd.add_argument("--pilot", action="store_true")
    cmd.add_argument("--chunks", nargs="+", choices=CHUNKS)
    args = cmd.parse_args()
    run(args.folder, args.panels, check=args.check, pilot=args.pilot, chunks=args.chunks)
