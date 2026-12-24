"""Export a checkpoint's actual actions on every reachable instructional state.

The offline app never calls Python, an API or an optimizer. Its table contains
one action per state, not a hidden-row key. Rebuild after the panel set changes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from .check import PAGE, panels
from experiments.native import inputs
from experiments.train import restore

BLOCK = re.compile(
    r'(<script id="choices" type="application/json">\n)(.*?)(\n</script>)', re.DOTALL
)


def states(t, budget):
    layer = {t.full}
    for steps in range(budget, 0, -1):
        valid = [s for s in sorted(layer) if t.splitters(s)]
        if valid:
            yield steps, valid
        layer = {
            child for s in layer for col in t.columns for child in (s & col, s & ~col) if child
        }


@torch.no_grad()
def trace(actor, t, budget):
    answers = {}
    for steps, live in states(t, budget):
        x, mask = inputs(t.n, [t.columns] * len(live), steps, live)
        actions = actor(torch.from_numpy(x), torch.from_numpy(mask)).argmax(1).tolist()
        for s, choice in zip(live, actions, strict=True):
            if choice not in t.splitters(s):
                raise ValueError("model chose an unavailable measurement")
            answers[str(s * (budget + 1) + steps)] = choice
    return answers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    model, metadata = restore(args.checkpoint)
    if metadata["mode"] != "smol" or metadata["seed"] != "101":
        raise ValueError("The bench uses the first paired numerical selector")
    choices = {}
    for name, b, slot, pair in panels():
        choices[name] = [trace(model, panel.compile(), b) for panel in pair]
    html = PAGE.read_text()
    if args.refresh:
        payload = json.dumps(choices, sort_keys=True, separators=(",", ":"))
        updated = BLOCK.sub(lambda m: m[1] + payload + m[3], html)
        if html != updated:
            PAGE.write_text(updated)
    if choices != json.loads(BLOCK.search(PAGE.read_text())[2]):
        raise ValueError("stale or missing action table")
    print("Model choices verified", sum(len(d) for arms in choices.values() for d in arms))


if __name__ == "__main__":
    main()
