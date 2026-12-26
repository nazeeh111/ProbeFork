"""A post hoc public planning control on the original placement systems.

Two ordinary tests optimize a bound on single-step coverage. The final
operation is chosen after those measurements. No model fitting is involved.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from io import StringIO
import json
from pathlib import Path

import numpy as np

from probefork import Table, UnknownEpisode

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "results/placement"
SPLITS = ("aperture", "phase", "homometry", "rewire", "adder")


def require(ok, *messages):
    if not ok:
        raise ValueError(*messages)


def design(versions, order):
    """Return the explicit three-level tree in heap order and its count and cost."""
    changed, = (i for i, (x, y) in enumerate(zip(*versions, strict=True)) if x != y)
    ordinary = tuple(i for i in order if i != changed)
    columns = tuple(x | (y << 16) for x, y in zip(*versions, strict=True))
    full = (1 << 32)-1

    def n(live):
        return ((live & 65535) | (live >> 16)).bit_count()

    def children(live, j):
        yes = live & columns[j]
        return live ^ yes, yes

    def win(live):
        return live.bit_count() if n(live) == 1 else 0

    parts = [full]
    for j in order:
        parts = [piece for c in parts for piece in children(c, j) if piece]
    marked = sum(c for c in parts if n(c) == 1)

    def bound(live):
        possible = (marked & live).bit_count()
        return possible if n(live) <= 2 else min(2, possible)

    def best(live, menu, score):
        proposals = ((sum(map(score, children(live, j))), j) for j in menu
                     if live & columns[j] not in (0, live))
        return max(proposals, key=lambda x: x[0], default=(score(live), -1))

    def second(live):
        return best(live, ordinary, bound)

    first = best(full, ordinary, lambda state: second(state)[0])[1]
    require(first != -1, "no ordinary split")
    actions = [first]+[-1]*6
    wins, purchases = 0, 32
    for i, branch in enumerate(children(full, first), 1):
        _, j = second(branch)
        if j == -1:
            leaves = [(i, branch)]
        else:
            actions[i] = j
            purchases += branch.bit_count()
            leaves = list(enumerate(children(branch, j), 2*i+1))
        for position, cell in leaves:
            value, last = best(cell, order, win)
            require(value <= bound(cell), "bound violation")
            if value > win(cell):
                purchases += cell.bit_count()
                actions[position] = last
            wins += value
    return tuple(actions), wins, purchases


def execute(versions, tree):
    """Run the tree against the official verifier for all private settings and names."""
    tables = tuple(Table(16, tuple(cols)) for cols in versions)
    successes = cost = 0
    for world in range(32):
        ep = UnknownEpisode(tables, *divmod(world, 16), 3, target="specimen")
        state = ep.observe()
        index = 0
        while index < 7 and tree[index] != -1:
            state = ep.measure(tree[index])
            index = 2*index+1+state.history[-1][1]
        result = ep.submit(state.prove())
        require(result.valid and result.reward in (0, 1), "invalid report", world)
        successes += result.reward
        cost += result.spent
    return successes, cost


def audit(name, replay=False):
    with gzip.open(STUDY/"data"/(name+".jsonl.gz"), "rt", encoding="utf8") as f:
        items = [json.loads(line) for line in f]
    with np.load(STUDY/"deployment"/(name+".npz"), allow_pickle=False) as z:
        order, columns, forced = (z[k] for k in ("priority", "columns", "forced"))
    require(len(items)*2 == len(columns) == len(order), "incomplete system list", name)
    for i, item in enumerate(items):
        arms = item["columns"]
        require(np.array_equal(order[2*i], order[2*i+1]), "different priorities", i)
        priority = tuple(map(int, order[2*i]))
        require(sorted(priority) == list(range(7)), "priority permutation")
        counts = np.asarray(item["forced"])
        require(np.array_equal(counts, forced.reshape(-1, 2, 7)[i]), "oracle disagreement", i)
        record = dict(cohort=name, system=item["id"], shared=int(counts.sum(0).max()),
                      optimal=int(counts.max(1).sum()))
        pairs = []
        for side, key in enumerate(("y", "z")):
            menus = [arms["x"], arms[key]]
            require(np.array_equal(menus, columns[2*i+side]), "different public tables", i)
            tree, successes, cost = design(menus, priority)
            require(successes <= counts[side, tree[0]], "forced ceiling", i)
            if replay:
                require((successes, cost) == execute(menus, tree), "verification", i, side)
            record["tree_"+key] = " ".join(map(str, tree))
            pairs.append((tree[0], successes, cost))
        yield dict(record, wins=sum(r[1] for r in pairs), purchases=sum(r[2] for r in pairs),
                   switch=int(pairs[0][0] != pairs[1][0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", action="store_true", help="also submit 53,248 exact world reports")
    p.add_argument("--out", type=Path, help="create a new CSV instead of checking records.csv")
    args = p.parse_args()
    all_rows = []
    for name in SPLITS:
        rows = list(audit(name, args.episodes))
        print(name, len(rows), *(sum(r[k] for r in rows)
                                 for k in ("shared", "wins", "optimal", "purchases", "switch")),
              flush=True)
        all_rows.extend(rows)
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=all_rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(all_rows)
    raw = buffer.getvalue().encode()
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    else:
        require(raw == (HERE/"records.csv").read_bytes(), "different decisions")


if __name__ == "__main__":
    main()
