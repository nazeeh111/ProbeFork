"""Apply the intervention after feature construction, keeping tie priorities fixed."""

from copy import copy
import json

import numpy as np

from tools.unknownreplay import ROOT, require
from tools.unknownreplay.compare import manifest
from tools.unknownreplay.evidence import worlds
from tools.unknownreplay.grid import Grid, STATES, greedy, maximizers, trees
from tools.unknownreplay.inputs import inventory, parameters, systems
from tools.unknownreplay.pricing import general

from .classical import RULES, classical

SOURCE = ROOT / "results/unknown"


def ordinary_check(g, slot):
    """The two sets of surviving names coincide before buying the changed test."""
    axes = np.array([sum(1 << j for j, _ in state) for state in STATES])
    before = (axes[None, :] & (1 << slot[:, None])) == 0
    require(
        np.array_equal(g.live[before] & 65535, g.live[before] >> 16), "unaligned ordinary state"
    )
    # Independent optimal-count and optimal-charge check only. Never
    # present the erased table to any learned scorer.
    erased = g.columns.copy()
    erased[np.arange(g.systems), :, slot] = 0
    simple = Grid(erased)
    return general(simple, simple.w, simple.w * (simple.specimens == 1))[:2]


def intervene(g, bank, order, slot, original):
    legal = g.legal & (np.arange(7)[None, None, :] != slot[:, None, None])
    restricted = copy(g)
    restricted.legal = legal
    winners = maximizers(restricted, bank)
    keep = original & ~np.left_shift(np.uint8(1), slot.astype(np.uint8))[None, :, None]
    require(not np.any((keep != 0) & (winners != keep)), "surviving maximizers changed")
    require(np.all((winners == 0) == ~legal.any(axis=-1)), "premature or missing stop")
    first = trees(greedy(original, order))
    second = trees(greedy(winners, order))
    # Whenever a path first changes, it must have taken the banned test there.
    same = first == second
    for i in range(7):
        if i:
            same[:, :, i] &= same[:, :, (i - 1) // 2]
        parent = True if i == 0 else same[:, :, (i - 1) // 2]
        require(
            not np.any(parent & ~same[:, :, i] & (first[:, :, i] != slot)), "unrelated path change"
        )
    return first, second


def analyze(key, bank):
    ids, cols = systems(key)
    g = Grid(cols)
    slot = (cols[:, 0] != cols[:, 1]).argmax(axis=1)
    oracle, cost = ordinary_check(g, slot)
    with np.load(SOURCE / f"deployment/{key}.npz", allow_pickle=False) as data:
        require(
            np.array_equal(data["ids"], ids) and np.array_equal(data["columns"], cols),
            "wrong population",
        )
        names = data["roster"].tolist()
        order = data["priority"]
        original = maximizers(g, bank)
        require(np.array_equal(original, data["maximizers"]), "changed weights or scores")
        learned = intervene(g, bank, order, slot, original)
        labels = [*RULES, *bank]
        ix = [i for i, x in enumerate(labels) if x in names or x == "dp"]
        ref = [names.index("specimen" if labels[i] == "dp" else labels[i]) for i in ix]
        moves = []
        runs = []
        for restricted in (0, 1):
            active = slot if restricted else [-1] * len(slot)
            rules = classical(g, order, active)
            actions = np.concatenate((rules, learned[restricted]))
            trace, used, _ = worlds(g, actions)
            if not restricted:
                require(np.array_equal(actions[ix], data["actions"][ref]), "original decision")
                for field in ("specimen", "spent", "live"):
                    require(
                        np.array_equal(trace[field][ix], data[field][ref]), "original return", field
                    )
                bought = used
            else:
                require(
                    not used.any() and not (actions == slot[None, :, None]).any(),
                    "forbidden action",
                )
                require(
                    np.array_equal(trace["specimen"], trace["assisted"]),
                    "ordinary public and informed verdicts disagree",
                )
                for field in ("spent", "live"):
                    altered = trace[field] != runs[0][field]
                    require(not np.any((altered & ~bought)[len(RULES) :]), "unaffected path", field)
            moves.append(actions)
            runs.append(trace)
    wins = np.stack([x["specimen"] for x in runs])
    spent = np.stack([x["spent"] for x in runs])
    totals = wins.sum(axis=-1)
    dp = totals[:, RULES.index("dp")]
    require(np.all(totals <= dp[:, None, :]) and np.all(dp[0] >= dp[1]), "optimality")
    require(
        np.array_equal(dp[1], oracle) and np.array_equal(spent[1, RULES.index("dp")].sum(1), cost),
        "ordinary optimum",
    )
    for left, right in (("fixed", "split"), ("split", "replan")):
        require(
            np.all(totals[:, RULES.index(left)] <= totals[:, RULES.index(right)]),
            "batch domination",
            left,
            right,
        )
    return dict(
        ids=ids,
        priority=order,
        slot=slot.astype(np.int8),
        roster=np.array(labels),
        moves=np.stack(moves),
        specimen=wins,
        spent=spent,
        used=bought,
    )


def load():
    seeds, receipts = inventory(SOURCE, False)
    header = json.loads((ROOT / "tools/unknownreplay/evidence.json").read_bytes())["summary"]
    require(receipts == header["reports"], "source reports")
    manifest(SOURCE, header, seeds)
    return parameters(SOURCE, seeds)
