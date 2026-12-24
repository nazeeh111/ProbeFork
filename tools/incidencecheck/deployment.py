"""Re-score incidence policies and compare every action on the released systems."""

from __future__ import annotations

import csv
import json
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from tools.handoffcheck.geometry import Layer, Menus
from tools.handoffcheck.policies import controls

from . import require
from .core import Data, initial, logits, moments
from .fit import MODES, PROTOCOL, SEEDS, digest, inputs, read
from .population import STREAM, catalogs

BASELINES = ("entropy", "classes", "rollout", "fixed", "oracle")
ARMS = ("left", "right")
BUDGETS = (3, 4)
FULL = 65535
SHIFTS = np.arange(16, dtype=np.uint32)


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        require(len(set(f.files)) == len(f.files), "duplicate archive entries")
        return {k: f[k] for k in f.files}


def same(got, want, where):
    require(np.array_equal(got, want), where)


def refits(folder, seeds):
    """Bind each checkpoint and training table row to the archived run."""
    csv_path = folder / "tables/training.csv"
    with csv_path.open(encoding="utf8", newline="") as f:
        training = list(csv.DictReader(f))
    expected, networks, hashes = [], {}, {}
    for seed in seeds:
        source = initial(seed)
        networks[f"initial:{seed}"] = {k: p.detach().double() for k, p in source.items()}
        draws = set()
        for mode in MODES:
            logs, a, w = read(folder, mode, seed)
            n = len(logs)
            last = logs[-1]
            require(set(w) == set(source), "network keys")
            for k, p in w.items():
                require(
                    p.dtype == torch.float32
                    and p.shape == source[k].shape
                    and torch.isfinite(p).all().item(),
                    "parameters " + k,
                )
            name = f"{mode}:{seed}"
            networks[name] = {k: p.double() for k, p in w.items()}
            expected.append(
                {
                    "method": mode,
                    "seed": seed,
                    "steps": n,
                    "episodes": 96 * n,
                    "padded": 336 * n,
                    "measured": int((a["tests"] != -1).sum()),
                    "solved": int(a["reward"].sum()),
                    "exposure": last["exposure"],
                    "history": last["trace"],
                    "gradient": sha256(a["gradient"].tobytes()).hexdigest(),
                    "weights": last["weights"],
                    "cpu": last["cpu"],
                    "wall": last["wall"],
                }
            )
            draws.add(last["exposure"])
            for ext in ("jsonl", "npz", "safetensors"):
                path = folder / "weights" / f"{mode}-{seed}.{ext}"
                hashes[path.name] = digest(path)
        require(len(draws) == 1, "schedule mismatch")
    same_files = {p.name for p in (folder / "weights").iterdir()}
    require(same_files == set(hashes), "training population")
    require(training == [{k: str(v) for k, v in r.items()} for r in expected], "training table")
    return networks, hashes


def pilot(pairs):
    columns = pairs[:8]
    slot = (columns[:, 0] != columns[:, 1]).argmax(1)
    return {
        "ids": np.array([str(i) for i in range(8)]),
        "original": columns,
        "slot": slot,
        "perm": np.broadcast_to(np.arange(7), (8, 7)),
    }


def meta(pool, rng):
    cols = np.array([[r["columns"][arm] for arm in ARMS] for r in pool], dtype=np.uint32)
    return {
        "ids": np.array([r["id"] for r in pool]),
        "original": cols,
        "slot": np.array([r["family"]["slot"] for r in pool]),
        "perm": np.array([rng.permutation(7) for _ in pool]),
    }


def observation_bank(columns, states, budget):
    """Compute once per original menu and live word, ignoring any truth index."""
    blocks = []
    for lo in range(0, len(states), 192):
        s = states[lo : lo + 192]
        blocks.append(moments(columns[s >> 16], s & FULL, budget))
    return Data(*(torch.cat(v) for v in zip(*blocks, strict=True)))


def first_only_match(columns):
    different = []
    for start in range(0, len(columns), 64):
        x = columns[start : start + 64]
        live = np.full(len(x), FULL, dtype=np.uint32)
        a, b = [moments(x[:, i], live, 3) for i in range(2)]
        for key in ("mask", "first", "sizes"):
            require(torch.equal(getattr(a, key), getattr(b, key)), "pooled information")
        different.extend((a.second != b.second).flatten(1).any(1).tolist())
    return np.array(different)


def advance(columns, live, actions):
    """Intersect with the rows predicting the response of each actual truth."""
    who = np.arange(len(columns))[:, None]
    choice = columns[who, np.maximum(actions, 0)]
    bit = (choice >> SHIFTS) & 1
    updated = live & np.where(bit, choice, FULL ^ choice)
    active = actions >= 0
    require(not ((updated == live) & active).any(), "uninformative purchase")
    return np.where(active, updated, live)


@torch.inference_mode()
def learned(original, perm, budget, networks, tests, roots, summary):
    """Rebuild network trees in input order, applying priority after scoring."""
    n = len(original)
    count = len(networks)
    take = original[np.arange(n)[:, None], perm]
    owner = np.arange(n, dtype=np.uint32)[:, None]
    live = np.full((count, n, 16), FULL, dtype=np.uint32)
    for t in range(budget):
        # A model has a section of the state bank. Every compatible truth
        # follows its section's one decision, including at an early stop.
        allkeys, which = np.unique(live | (owner << 16), return_inverse=True)
        which = which.reshape(live.shape)
        bank = observation_bank(original, allkeys, budget - t)
        act = np.empty(live.shape, dtype=np.int8)
        for p, (name, weights) in enumerate(networks.items()):
            ix, where = np.unique(which[p], return_inverse=True)
            pos = torch.from_numpy(ix)
            data = Data(*(v.index_select(0, pos) for v in bank)).double()
            raw = logits(weights, data, name.startswith("pooled:")).numpy()
            require(np.isfinite(raw).all() and (np.abs(raw) <= 1e9).all(), "nonfinite scores")
            # The source uses priority order on its input columns. This
            # replay keeps the original order until the scores are known.
            rounded = np.rint(raw * 1_000_000).astype(np.int64)
            panel = allkeys[ix] >> 16
            values = np.take_along_axis(rounded, perm[panel], axis=1)
            if not t:
                same(values, roots[p], "root scores " + name)
            active = data.mask.any(1).numpy()
            choice = np.where(active, values.argmax(1), -1)
            act[p] = choice[where.reshape(n, 16)]
            summary["open_model_states"] += int(active.sum())
            summary["legal_logits"] += int(data.mask.sum().item())
            tie = (values == values.max(1, keepdims=True)).sum(1) > 1
            summary["maximum_ties"] += int((tie & active).sum())
        same(act, tests[..., t], f"learned decision {t + 1}")
        live = advance(take, live, act)
    return live


def classical(columns, slot, budget, tests, a):
    """Solve all reachable controls by independent backwards enumeration."""
    menus = Menus(columns)
    winners, fixed = menus.fixed(budget)
    keys = (np.arange(len(columns), dtype=np.uint32) << 16) | FULL
    layers = [Layer(menus, keys)]
    for _ in range(budget):
        layers.append(layers[-1].expand(menus))
    result = controls(layers, fixed, slot)
    for k, x in (
        ("q", result["q"]),
        ("costs", result["cost"]),
        ("fixed", winners),
        ("subset", fixed),
        ("cell", menus.cell),
    ):
        same(a[k], x, "classical " + k)
    node = np.broadcast_to(np.arange(len(columns))[:, None], tests.shape[:-1])
    live = np.full(node.shape, FULL, dtype=np.uint32)
    stopped = np.zeros(node.shape, dtype=bool)
    for i, layer in enumerate(layers[:-1]):
        act = np.stack(
            [
                layer.actions["E" if name == "entropy" else name][node[p]]
                for p, name in enumerate(BASELINES)
            ]
        )
        act[stopped] = -1
        same(act, tests[..., i], f"classical decision {i + 1}")
        stopped |= act < 0
        live = advance(columns, live, act)
        answer = (columns[np.arange(len(columns))[:, None], act] >> SHIFTS) & 1
        node = np.where(stopped, 0, layer.next[node, act, answer])
    return live


def one_arm(original, perm, slot, budget, networks, a, summary):
    m = len(networks)
    shape = (m + len(BASELINES), len(original), 16, budget)
    tests = a["tests"]
    require(tests.shape == shape and tests.dtype == np.int8, "test shape")
    require(a["root"].shape == (m, len(original), 7) and a["root"].dtype == np.int64, "root shape")
    ordered = np.take_along_axis(original, perm, axis=1)
    extra = (perm == slot[:, None]).argmax(1)
    control = classical(ordered, extra, budget, tests[m:], a)
    pieces = []
    for start in range(0, len(original), 32):
        s = slice(start, start + 32)
        pieces.append(
            learned(original[s], perm[s], budget, networks, tests[:m, s], a["root"][:, s], summary)
        )
    live = np.concatenate((np.concatenate(pieces, axis=1), control))
    same(live, a["live"], "final survivor sets")
    spent = (tests >= 0).sum(3)
    same(spent, a["spent"], "test costs")
    won = live == a["cell"]
    cert = won.sum(2)
    same(cert[-1], a["q"][:, 0], "optimal adaptive score")
    same(spent[-1].sum(1), a["costs"][:, 0], "optimal cost")
    same(cert[-2], a["fixed"], "fixed optimum")
    opener = tests[:, :, 0, 0]
    best = a["q"][:, 0]
    after = a["q"][np.arange(len(original)), opener + 1]
    require((cert <= after).all() and (after <= best).all(), "conditional score")
    summary["episodes"] += int(won.size)
    summary["selected_tests"] += int(spent.sum())
    summary["root_logits"] += a["root"].size
    return {
        "success": cert / 16,
        "identified": (won & (np.bitwise_count(live) == 1)).sum(2) / 16,
        "tests": spent.sum(2) / 16,
        "forced": after / 16,
        "best": best / 16,
        "opening": opener,
        "survivors": np.bitwise_count(live).sum(2) / 16,
    }


ARM_KEYS = ("tests", "live", "spent", "cell", "q", "costs", "fixed", "subset", "root")


def panel(file, metadata, budget, networks, summary):
    a = archive(file)
    require(
        set(a) == {*metadata, *ARM_KEYS, "names", "arms", "columns", "distinct"}, "panel fields"
    )
    same(a["names"], tuple(networks) + BASELINES, "network order")
    same(a["arms"], ARMS, "arms")
    for k, want in metadata.items():
        same(a[k], want, k)
    original = metadata["original"]
    perm = metadata["perm"]
    ordered = np.take_along_axis(original, perm[:, None, :], axis=2)
    same(a["columns"], ordered, "permuted columns")
    same(
        original[:, 0] != original[:, 1],
        metadata["slot"][:, None] == np.arange(7),
        "upgraded test index",
    )
    distinct = first_only_match(original)
    same(a["distinct"], distinct, "second moment differences")
    parts = []
    for arm in (0, 1):
        data = {k: a[k][arm] for k in ARM_KEYS}
        parts.append(
            one_arm(original[:, arm], perm, metadata["slot"], budget, networks, data, summary)
        )
    changed = (a["root"][0] != a["root"][1]).any(-1)
    require(not (changed & ~distinct).any(), "unequal scores on identical inputs")
    pooled = [i for i, name in enumerate(networks) if name.startswith("pooled:")]
    require(not changed[pooled].any(), "pooled opening scores changed by arm")
    return parts


def replay(folder, *, smoke=False, regenerate=False):
    """Return verified per-arm outcomes, archive fingerprints and test counts."""
    training = inputs()
    seeds = (408,) if smoke else SEEDS
    networks, hashes = refits(folder, seeds)
    if smoke:
        designs = {"training": pilot(training)}
        exclusions = {}
        population = {}
    else:
        pools, exclusions, population = catalogs(folder, regenerate=regenerate)
        rng = np.random.Generator(np.random.PCG64(1994000))
        designs = {cohort: meta(rows, rng) for cohort, rows in pools.items()}
    results = {}
    evidence = {}
    paths = {}
    for cohort, info in designs.items():
        summary = Counter()
        results[cohort] = {}
        for b in BUDGETS:
            file = folder / "deploy" / f"{cohort}-{b}.npz"
            paths[file.name] = digest(file)
            results[cohort][b] = panel(file, info, b, networks, summary)
        evidence[cohort] = dict(summary)
    receipt = {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "data": {} if smoke else STREAM,
        "exclusions": exclusions,
        "results": paths,
        "training": digest(folder / "tables/training.csv"),
    }
    require({p.name for p in (folder / "deploy").iterdir()} == set(paths), "deployment roster")
    require(json.loads((folder / "evaluation.json").read_bytes()) == receipt, "evaluation record")
    return results, {
        "population": population,
        "deployments": evidence,
        "files": hashes,
        "evaluation": digest(folder / "evaluation.json"),
    }
