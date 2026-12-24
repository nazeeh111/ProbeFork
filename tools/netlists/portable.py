"""Independent public API replay of all accepted draws and the bundled selector.

This optional audit measures disagreement with the batched float32 engine.
It never changes the scored actions. NumPy is used only for loading archived
arrays. The generator, inference, reader and decisions use the standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from probefork import Selector, indices, prove, verify

from . import Bench, LastCheck
from .devices import DESIGNS, require
from .systems import RESULTS, ROLES
from .tables import read_archive


def policy_paths(table, selector, h):
    """Expand a decision tree on public states, receiving actual bits from the table."""
    paths = [None] * table.n
    winners = [False] * table.n

    def visit(history):
        live = table.survivors(history)
        j = selector.choose(live, h - len(history))
        if j is not None:
            visit((*history, (j, 0)))
            visit((*history, (j, 1)))
        else:
            decision = prove(table, history)
            require(verify(table, history, decision, budget=h), "invalid public proof")
            for row in decision.candidates:
                paths[row] = [test for test, _ in history] + [-1] * (h - len(history))
                winners[row] = decision.verdict != "unresolved"

    visit(())
    require(all(path is not None for path in paths), "unvisited truth")
    return paths, winners


def guard_branch(t, model, h, expected, guard, index):
    """Replay the original policy on the rival via the public controller interface."""
    history = ()
    while len(history) < h:
        live = t.survivors(history)
        choices = {expected[i][len(history)] for i in indices(live)}
        require(len(choices) == 1, "proposal depends on private information")
        action = choices.pop()
        j = model.choose(history, h, action if action >= 0 else None)
        if j == t.m:
            require(
                live == guard["prefix"][index] and len(history) + 1 == guard["rival_tests"][index],
                "different prefix under public API",
            )
            end = (*history, (j, 1 - model.nominal_bit))
            answer = prove(model.augmented, end)
            require(
                answer.candidates == (t.n,) and verify(model.augmented, end, answer, budget=h),
                "wrong protected verdict",
            )
            return
        history = (*history, (j, model.rival[j]))
    raise ValueError("missing rival measurement")


def run(folder):
    with gzip.open(folder / "guard.jsonl.gz", "rt") as f:
        protected = {(r["id"], r["budget"]): r for r in map(json.loads, f)}
    total = Counter()
    differences = []
    for name in DESIGNS:
        maker = Bench(name)
        d = {h: read_archive(folder / f"{name}-{h}.npz") for h in (3, 4)}
        with gzip.open(folder / f"{name}.jsonl.gz", "rt") as f:
            systems = list(map(json.loads, f))
        count = Counter()
        pos = 0
        for r in systems:
            paired = r["regime"] == "parity"
            case = maker.draw(r["seed"], matched=paired, attempts=1)
            require([x._asdict() for x in case.hypotheses] == r["faults"], "draw changed")
            count.update(systems=1)
            for side in ROLES[r["regime"]]:
                p = getattr(case.fixture, side) if paired else case.fixture
                t = p.compile()
                require(list(t.columns) == r["columns"][side], "different archived response")
                policy = Selector(t)
                key = r["id"] + "/" + side
                count.update(menus=1)
                for h, batch in d.items():
                    require(batch["ids"][pos] == key, "wrong archive ordering")
                    i = batch["names"].tolist().index("smol:101")
                    old = batch["traces"][i, pos].tolist()
                    target = (batch["live"][i, pos] == batch["cell"][pos]).tolist()
                    fresh, won = policy_paths(t, policy, h)
                    paths = sum(a != b for a, b in zip(fresh, old, strict=True))
                    changed = sum(a != b for a, b in zip(won, target, strict=True))
                    count.update(
                        paths=16,
                        different=paths,
                        outcomes=changed,
                        score_difference=sum(won) - sum(target),
                    )
                    if paths:
                        differences.append(
                            dict(
                                id=key,
                                budget=h,
                                paths=paths,
                                outcomes=changed,
                                delta=sum(won) - sum(target),
                            )
                        )
                    if r.get("capability"):
                        model = LastCheck(t, r["peer"][side], r["capability"]["bit"])
                        guard_branch(t, model, h, old, protected.pop((key, h)), i)
                        count.update(guards=1)
                pos += 1
        total.update(count)
        print(name, dict(count), flush=True)
    require(not protected, "incomplete guard replay")
    print(json.dumps(dict(totals=dict(total), differences=differences), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    run(parser.parse_args().folder)
