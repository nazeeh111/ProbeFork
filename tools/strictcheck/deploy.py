"""Check every deterministic decision and count the measurements it uses.

The census reader assigns a support of physical response words to every
graph node. A separate dynamic program below uses these support sets
rather than the producer's graph pointers. It accounts for actual depth,
including earlier completion, across every branch and global tie priority.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from tools import check_census as census
from tools import check_contexts as checks

from .population import CENSUS, MODES, SEEDS, require
from .records import bank

NAMES = ("entropy", "last", *(f"{m}:{s}" for s in SEEDS for m in ("initial", *MODES)))
KINDS = tuple(name.startswith("restricted:") for name in NAMES)


def score_bank(folder, *, weights=True):
    """Read logits and, on request, check every float with the archived checkpoint."""
    with np.load(folder / "deploy/logits.npz", allow_pickle=False) as src:
        require(sorted(src.files) == ["bank", "logits", "names"], "logit keys")
        require(tuple(src["names"].tolist()) == NAMES[2:], "model roster changed")
        features, logits = src["bank"], src["logits"]
    with np.load(CENSUS / "logits.npz", allow_pickle=False) as src:
        require(np.array_equal(features, src["bank"]), "different feature bank")
    require(
        features.dtype == logits.dtype == np.float32
        and features.shape == (1846, 34)
        and logits.shape == (72, 1846)
        and np.isfinite(logits).all(),
        "invalid score matrix",
    )
    keys = {v.tobytes(): i for i, v in enumerate(features.astype("<f4", copy=False))}
    require(len(keys) == len(features), "duplicated feature")
    if weights:
        import torch

        checks.load_numeric(strict=True)
        frozen = bank()
        x = torch.from_numpy(features[:, None, :])
        valid = np.ones((len(keys), 1), dtype=bool)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            for name, expected in zip(NAMES[2:], logits, strict=True):
                mode, s = name.split(":")
                actor = checks.actor(int(s), frozen)
                if mode != "initial":
                    cfg, values = checks.load_weights(
                        folder / "weights" / f"{mode}-{s}.safetensors", frozen
                    )
                    require(cfg["mode"] == mode and cfg["seed"] == int(s), "misassigned checkpoint")
                    actor.load_state_dict(
                        {k: torch.from_numpy(v) for k, v in values.items()}, strict=True
                    )
                raw = checks.logits(actor, x, valid)
                require(
                    np.array_equal(raw[:, 0].numpy(), expected),
                    f"recomputed scores differ for {name}",
                )
    return keys, logits


def graph(folder, n, samples):
    records = [r for r in samples if r[0] == n]
    with np.load(CENSUS / f"rows{n}.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("support", "nodes", "last", "features", "q", "weights")}
    require(
        np.array_equal(data["support"], [[a, b] for _, _, a, b, *_ in records]), "wrong supports"
    )
    require(np.array_equal(data["weights"], [r[1] for r in records]), "wrong census weights")
    require(
        np.array_equal(data["q"], [q for r in records for q in r[4:]]), "wrong reference scores"
    )
    with np.load(folder / "deploy" / f"rows{n}.npz", allow_pickle=False) as f:
        require(sorted(f.files) == ["events", "names", "ties"], "wrong deployment fields")
        require(tuple(f["names"].tolist()) == NAMES, "deployment roster")
        data.update(events=f["events"], ties=f["ties"])
    require(
        data["events"].shape == (len(NAMES), 2 * len(records), 120, 4)
        and data["ties"].shape == (len(NAMES), len(data["nodes"]))
        and data["events"].dtype == data["ties"].dtype == np.uint8,
        "wrong decisions or events",
    )
    # inspect_graph uses the old labels only to choose a feature map. Verify
    # the exact map assignment in every slot before reusing that implementation.
    require(
        KINDS == tuple(s.startswith("smol_summary:") for s in census.POLICIES),
        "census feature-map convention changed",
    )
    return data


def outcomes(tasks, children):
    """Compare direct and one-step decisions under each common order.

    Task fields give size, maximizing actions, five smaller child sizes,
    and the ten child identifiers. A subtree response has four columns,
    direct success and cost followed by replanned success and cost.
    """
    priorities = np.array(census.ORDERS)
    best = np.zeros((32, 120), dtype=np.uint8)
    for mask in range(1, 32):
        hit = (mask >> priorities) & 1
        best[mask] = priorities[np.arange(120), hit.argmax(1)]
    selected = np.empty((len(tasks), 120, 6), dtype="u1")
    for start in range(0, len(tasks), 256):
        x = tasks[start : start + 256]
        size = x[:, 0, None]
        direct = best[x[:, 1]]
        balance = x[:, 2:7, None]
        total = children[x[:, 7::2]] + children[x[:, 8::2]]
        # The lookahead comparison simulates direct continuations, including
        # on branches which will later choose a different replanned action.
        potential = total[..., 0]
        score = np.where(balance == 0, -1, 11 * potential.astype(np.int16) + balance)
        winners = score == score.max(1, keepdims=True)
        lookup = np.packbits(winners, axis=1, bitorder="little")[:, 0, :]
        rollout = best[lookup, np.arange(120)]
        side = np.arange(len(x))[:, None]
        d = total[side, direct, np.arange(120)]
        r = total[side, rollout, np.arange(120)]
        require(
            (r[..., 2] >= r[..., 0]).all() and (r[..., 0] >= d[..., 0]).all(), "bad one-step result"
        )
        row = np.stack(
            (direct, d[..., 0], rollout, r[..., 2], size + d[..., 1], size + r[..., 3]), axis=2
        )
        require((row[:, :, 4:] <= size[:, :, None] * 3).all(), "excess expenditure")
        selected[start : start + len(x)] = row
    return selected


def replay(levels, data):
    """Calculate all row counts without using the study's C++ policy evaluator."""
    width = len(NAMES)
    supports, end, *_ = levels[0]
    mapping = np.broadcast_to(end[:, None], (len(end), width))
    bank = np.zeros((2, 120, 4), dtype="u1")
    bank[1, :, 0::2] = 1
    for h in (1, 2, 3):
        before = supports
        supports, terminal, balance, choices, edges = levels[h]
        active = np.flatnonzero(terminal < 0)
        spec = np.zeros((len(active), width, 17), dtype="i4")
        spec[:, :, 0] = np.bitwise_count(supports[active])[:, None]
        spec[:, :, 1] = choices[active]
        spec[:, :, 2:7] = balance[active, None, :]
        for j in range(5):
            valid = np.flatnonzero(balance[active, j])
            branches = edges[active[valid], j, :]
            addr = np.searchsorted(before, branches)
            require(np.array_equal(before[addr], branches), "missing child")
            spec[valid, :, 7 + 2 * j] = mapping[addr[:, 0]]
            spec[valid, :, 8 + 2 * j] = mapping[addr[:, 1]]
        tasks, inverse = census.separate(spec.reshape(-1, 17))
        result = outcomes(tasks, bank)
        codes = inverse.reshape(len(active), width)
        if h == 3:
            root = data["support"].ravel()
            pos = np.searchsorted(supports[active], root)
            require(np.array_equal(supports[active][pos], root), "missing root")
            costs = np.empty(data["events"].shape[:3] + (2,), dtype="u1")
            for i, expected in enumerate(data["events"]):
                full = result[codes[pos, i]]
                require(
                    np.array_equal(expected, full[:, :, :4]),
                    f"policy traversal differs in {NAMES[i]}",
                )
                costs[i] = full[:, :, 4:]
            return costs
        compress, ref = census.separate(result[:, :, [1, 4, 3, 5]].reshape(len(result), -1))
        # Only singletons stop before the budget is spent. They have one
        # successful row and no remaining expenditure under every priority.
        bank = np.empty((len(compress) + 1, 120, 4), dtype="u1")
        bank[:-1] = compress.reshape(-1, 120, 4)
        bank[-1] = [1, 0, 1, 0]
        mapping = np.full((len(supports), width), len(compress), dtype="i4")
        mapping[active] = ref[codes]
    raise ValueError("missing roots")


def rates(n, data, costs, names=NAMES):
    """Sum exact integer row counts, retaining the denominators within each size."""
    weights = data["weights"].astype("i8")
    both = weights.repeat(2)[:, None]
    scale = 2 * n * 120
    q = data["q"]
    best = q.max(1)
    out = {}
    for actor, (events, usage) in enumerate(zip(data["events"], costs, strict=True)):
        for k in (0, 1):
            label = ("step_" if k else "") + names[actor]
            first = events[:, :, 2 * k]
            success = events[:, :, 2 * k + 1]
            future = q[np.arange(len(q))[:, None], first]
            require((success <= future).all(), "impossible success")
            same = first[::2] == first[1::2]
            if not k and KINDS[actor]:
                require(same.all(), "different openings with restricted inputs")
            optimal = (future == best[:, None]).reshape(-1, 2, 120).all(1)
            out[label] = {
                "opening": Fraction(int((future * both).sum()), scale),
                "success": Fraction(int((success * both).sum()), scale),
                "both": Fraction(int((optimal * weights[:, None]).sum()), 120),
                "switch": Fraction(int(((~same) * weights[:, None]).sum()), 120),
                "tests": Fraction(int((usage[:, :, k] * both).sum()), scale),
            }
    return out
