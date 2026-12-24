"""Exact non-regression bounds and a set-preserving rollout. See RETENTION.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .merge import load, write_npz

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results"
PLAN = json.loads((ROOT / "experiments/run.json").read_text())
COHORTS = ("optics", "stress-circuit", "stress-optics", "repoptics")
HEURISTICS = ("entropy", "classes", "ec2", "last")
ROUTES = ("safe", "keep", "total")
CHUNK = 64


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def packed(wins):
    shift = np.arange(wins.shape[-1], dtype=np.uint32)
    return (wins.astype(np.uint32) << shift).sum(-1, dtype=np.uint32)


def combine(values, layer):
    # Index only the two successors of a single first test. Sibling survivor
    # masks are disjoint. Unused entries are removed by the action mask.
    return values[:, layer.next[:, :, 0]] | values[:, layer.next[:, :, 1]]


def take(masks, choice, layer):
    selected = np.take_along_axis(masks, choice[:, :, None], axis=-1)[:, :, 0]
    return np.where(layer.open, selected, layer.live)


def best(scores, layer, allowed=None):
    valid = layer.mask if allowed is None else allowed & layer.mask
    values = np.where(valid, scores, -1)
    require((values.max(-1)[:, layer.open] >= 0).all(), "lost every feasible action")
    return np.where(layer.open, values.argmax(-1), -1).astype(np.int8)


def plan(cols, n, h, agents):
    from . import lookahead as base

    layers = base.graph(n, cols, h)
    count = len(agents) + len(HEURISTICS)
    pairs = list(zip(layers[:-1], layers[1:], strict=True))[::-1]
    # Do not change the original neural batching even on the last chunk.
    for layer, child in pairs:
        layer.policy, layer.balance = base.selectors(layer, child, cols, n, agents)
    output = []
    for start in range(0, count, 8):
        k = min(8, count - start)
        leaves = layers[-1]
        terminal = np.broadcast_to(
            np.where(leaves.open, np.uint32(0), leaves.live), (k, len(leaves.live))
        )
        values = terminal
        for layer, _ in pairs:
            masks = combine(values, layer)
            layer.base = layer.policy[start : start + k]
            values = take(masks, layer.base, layer)
            score = 32 * np.bitwise_count(masks).astype(np.int32) + layer.balance
            allowed = (values[:, :, None] & ~masks) == 0
            layer.step = best(score, layer)
            layer.safe = best(score, layer, allowed)
        # "values" is the original root set, obtained by simulating all
        # feasible histories. No empirical outcome is supplied as a label.
        incumbent = values
        # The exact objectives keep the same root set on every branch.
        for priority in ("keep", "total"):
            opt = terminal
            for layer, _ in pairs:
                masks = combine(opt, layer)
                kept = np.bitwise_count(masks & incumbent[:, layer.owner, None]).astype(np.int32)
                total = np.bitwise_count(masks).astype(np.int32)
                score = (n + 1) * kept + total if priority == "keep" else (n + 1) * total + kept
                choice = best(score, layer)
                opt = take(masks, choice, layer)
                setattr(layer, priority, choice)
        output.append(
            dict(
                base_wins=incumbent,
                **{
                    attr: base.traverse(n, cols, layers, attr) for attr in ("base", "step", *ROUTES)
                },
            )
        )
    return {key: np.concatenate([piece[key] for piece in output]) for key in output[0]}


def column(row, j):
    return row["columns"][j]


def anchor(wins, result, saved, n):
    """Hard assertions linking both baselines and both optima at every root."""
    old = wins["base"]
    count = np.bitwise_count
    require(np.array_equal(old, result["base_wins"]), "unbound incumbent")
    require((count(wins["step"]) >= count(old)).all(), "step regression in total")
    for name in ("safe", "keep"):
        require((old & ~wins[name] == 0).all(), f"lost a case under {name}")
    require((count(wins["keep"]) >= count(wins["safe"])).all(), "exceeded preserving optimum")
    require((count(wins["total"]) == saved["q"][:, 0]).all(), "different maximum total")
    require(
        np.array_equal(count(wins["keep"]) == count(wins["total"]), old & ~wins["total"] == 0),
        "inconsistent minimum loss",
    )
    require((count(wins["total"]) >= count(wins["step"])).all(), "rollout above optimum")
    tied = count(wins["total"]) == count(wins["step"])
    require(
        (count(old & ~wins["total"])[tied] <= count(old & ~wins["step"])[tied]).all(),
        "a total maximizer preserves more than the optimum",
    )
    # Compare against previously archived case minima when these are present.
    if result.get("mandatory") is not None:
        require((result["mandatory"] & ~wins["total"] == 0).all(), "obligatory row missed")
        require((result["costly"] & wins["total"] == 0).all(), "costly row in optimizer")


def verify(data, saved, source, check_sample=False):
    from .evaluate import replay

    names = data["names"]
    k = len(names)
    require(
        k == 64
        and len(set(names)) == k
        and np.array_equal(names, saved["names"][:k])
        and list(saved["names"][k : 2 * k]) == ["step_" + j for j in names],
        "baseline names",
    )
    require(
        np.array_equal(data["ids"], saved["ids"]) and data["source"] == source, "changed inputs"
    )
    n = saved["cell"].shape[-1]
    columns = saved["columns"]
    paths = dict(
        base=saved["traces"][:k], step=saved["traces"][k : 2 * k], **{x: data[x] for x in ROUTES}
    )
    wins = {}
    for key, record in paths.items():
        require(record.shape == paths["base"].shape, "panel shape")
        replayed = []
        for i, route in enumerate(record):
            live, cell, _ = replay(n, columns, route)
            require(np.array_equal(cell, saved["cell"]), "full response class")
            if key in ("base", "step"):
                ref = i if key == "base" else k + i
                require(np.array_equal(live, saved["live"][ref]), "original evidence")
            replayed.append(packed(live == cell))
        wins[key] = np.stack(replayed)
    anchor(wins, data, saved, n)
    if check_sample:
        from probefork import Table, Retention, indices, coverage

        for j in (0, len(columns) - 1):
            table = Table(n, tuple(map(int, columns[j])))
            b = paths["base"].shape[-1]
            report = coverage(table, b)
            for label in ("entropy", "smol:101", "smol_standard:251"):
                i = list(names).index(label)
                orig = int(wins["base"][i, j])
                for key in ("keep", "total"):
                    oracle = Retention(table, indices(orig), first=key)
                    got = oracle.value(b)
                    actual = int(wins[key][i, j])
                    require(
                        (got.solved, got.kept) == (actual.bit_count(), (actual & orig).bit_count()),
                        "integer-weighted planner disagreement",
                    )
                    if key == "keep":
                        for a in indices(orig):
                            cost = report["rows"][a]["solve_loss"]
                            require(
                                cost is not None and cost <= report["optimum"] - got.solved,
                                "row constraint exceeds joint loss",
                            )
    return wins, paths


def source_data(file):
    ref = RELEASE / "lookahead/paths" / file
    return load(ref), hashlib.sha256(ref.read_bytes()).hexdigest()


def run(folder, *, check=False, resume=False, sample=False):
    if not check:
        import torch
        from .lookahead import MODES, load_agents

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        agents = [
            a
            for a in load_agents(RELEASE / "weights", MODES, PLAN["seeds"])
            if not a[0].startswith("init:")
        ]
        names = np.array([*HEURISTICS, *(k for k, _, _ in agents)])
    for cohort in COHORTS:
        for h in PLAN["horizons"]:
            for arm in ("left", "right"):
                file = f"{cohort}-{h}-{arm}.npz"
                target = folder / "paths" / file
                start = time.process_time()
                saved, source = source_data(file)
                n = saved["cell"].shape[-1]
                cols = saved["columns"]
                if not check and not (resume and target.is_file()):
                    groups = [
                        plan(cols[i : i + CHUNK], n, h, agents) for i in range(0, len(cols), CHUNK)
                    ]
                    records = {
                        key: np.concatenate([g[key] for g in groups], axis=1) for key in groups[0]
                    }
                    for step, key in enumerate(("base", "step")):
                        original = saved["traces"][step * len(names) : (step + 1) * len(names)]
                        require(
                            np.array_equal(original, records.pop(key)), f"different {key} actions"
                        )
                    write_npz(
                        target, ids=saved["ids"], names=names, source=np.array(source), **records
                    )
                data = load(target)
                row_case = RELEASE / "coverage/data" / file
                if row_case.exists():
                    prices = load(row_case)
                    require(np.array_equal(data["ids"], prices["ids"]), "inconsistent case IDs")
                    data.update(
                        mandatory=packed(prices["status"] == 3),
                        costly=packed(prices["status"] == 1),
                    )
                wins, _ = verify(data, saved, source, check_sample=True)
                print(
                    file,
                    "checked",
                    wins["base"].size,
                    "roots",
                    round(time.process_time() - start, 2),
                    "CPU s",
                    flush=True,
                )
                if sample:
                    return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--check", action="store_true")
    how.add_argument("--resume", action="store_true", help="reuse verified complete panels")
    p.add_argument("--sample", action="store_true", help="run only the first complete panel")
    args = p.parse_args()
    run(args.folder, check=args.check, resume=args.resume, sample=args.sample)
