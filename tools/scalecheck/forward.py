"""Optional independent forward calculation of tie probabilities on saved masks."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

from . import HORIZON, require
from .tables import menus


def _check(menu, folder, report):
    columns = menu.columns
    with np.load(folder / f"{menu.key}.npz", allow_pickle=False) as graph:
        actions = graph["actions"]
        index = {
            (int(h), int.from_bytes(live, "little")): j
            for j, (h, live) in enumerate(zip(graph["h"], graph["live"], strict=True))
        }

    @cache
    def best(s, h):
        if s.bit_count() == 1:
            return 1
        if not h:
            return 0
        return max(best(s & c, h - 1) + best(s & ~c, h - 1) for c in columns if 0 < (s & c) < s)

    checked = visits = 0
    for p, label in enumerate(report["order"]):
        # All policies on one small menu. On two larger ones use every
        # baseline plus both direct and rollout policies of the end seeds.
        if menu.key != "distance-minus-left" and p >= 5 and not label.endswith((":101", ":251")):
            continue
        solved = spent = ties = first = finished = Fraction(0)
        active = {(1 << menu.n) - 1: Fraction(1)}
        for h in range(HORIZON, -1, -1):
            nxt = defaultdict(Fraction)
            for s, probability in active.items():
                visits += 1
                n = s.bit_count()
                mask = int(actions[p, index[h, s]])
                if not mask:
                    require(
                        n == 1 or h == 0 or (label == "oracle" and best(s, h) == 0), "early stop"
                    )
                    if n == 1:
                        solved += probability
                    finished += n * probability
                    continue
                require(h and n > 1 and mask < (1 << len(columns)), "illegal continuation")
                spent += n * probability
                if mask.bit_count() > 1:
                    ties += n * probability
                branch = probability / mask.bit_count()
                for j, c in enumerate(columns):
                    if not (mask >> j) & 1:
                        continue
                    a, b = s & c, s & ~c
                    require(a and b, "uninformative test")
                    if h == HORIZON:
                        first += branch * (best(a, h - 1) + best(b, h - 1))
                    # Each survivor of the chosen branch inherits the same
                    # path probability. Merge paths that reach the same cell.
                    nxt[a] += branch
                    nxt[b] += branch
            mass = sum(s.bit_count() * p for s, p in nxt.items())
            require(finished + mass == menu.n, "probability mass changed")
            active = nxt
        observed = [str(x) for x in (solved, spent, ties, first)]
        require(observed == report["conditional"][menu.key]["totals"][label], f"{menu.key} {label}")
        checked += 1
    return checked, visits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="independent output created with --save")
    folder = parser.parse_args().folder
    report = json.loads((folder / "replication.json").read_text())
    selected = {"distance-minus-left", "distance-2-left", "union-3-right"}
    counts = [_check(m, folder, report) for m in menus() if m.key in selected]
    pairs, visits = map(sum, zip(*counts, strict=True))
    require(pairs == 399, "forward coverage")
    print(f"Forward replay matched {pairs} policy–table pairs over {visits:,} state visits.")


if __name__ == "__main__":
    main()
