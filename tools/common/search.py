"""Generate anytime common-purchase certificates from binary predictions alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .check import load, score_deployment, validate, verdict
else:
    from check import load, score_deployment, validate, verdict


class _Node:
    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = self.local = hi
        self.splits = None

    def refresh(self):
        actions = self.splits.values()
        self.lo = max(sum(x.lo for x in xs) for xs in actions)
        self.hi = min(self.local, max(sum(x.hi for x in xs) for xs in actions))
        if self.lo > self.hi:
            raise ArithmeticError("upper bound below feasible value")

    def frontier(self):
        # A largest-upper-bound action still has to be eliminated or attained.
        def rank(xs):
            return sum(x.hi for x in xs), sum(x.lo for x in xs)

        return max(max(self.splits.values(), key=rank), key=lambda x: x.hi - x.lo)


class _Menu:
    def __init__(self, columns, n):
        self.columns = columns
        self.full = (1 << n) - 1
        # Class masks are whole throughout any reachable branch.
        buckets = {0: self.full}
        for j, c in enumerate(columns):
            after = {}
            for w, mask in buckets.items():
                if mask & c:
                    after[w + (1 << j)] = mask & c
                if mask & ~c:
                    after[w] = mask & ~c
            buckets = after
        self.words = sorted(buckets)
        self.masses = [buckets[w].bit_count() for w in self.words]
        self.reps = [buckets[w] & -buckets[w] for w in self.words]
        # Preorder rivals by distance, then their integer word.
        self.rivals = []
        for i, w in enumerate(self.words):
            order = [(j, t ^ w) for j, t in enumerate(self.words) if i != j]
            self.rivals.append(sorted(order, key=lambda kv: kv[1].bit_count()))

    def partition(self, state):
        seen = set()
        for j, c in enumerate(self.columns):
            right = state & c
            if right not in (0, state) and right not in seen:
                yield j, state ^ right, right
                seen.update((right, state ^ right))

    def start(self, state, h, packing):
        size = state.bit_count()
        members = [i for i, bit in enumerate(self.reps) if state & bit]
        if len(members) <= h + 1:
            # Any informative test reduces the number of classes by at least one.
            return size, size
        if not h:
            return 0, 0
        cap = 1 << h
        if packing:
            forced = set()
            packs = []
            for i in members:
                mask = 0
                group = set()
                for j, diff in self.rivals[i]:
                    if self.reps[j] & state and not mask & diff:
                        mask |= diff
                        group.add(j)
                if len(group) > h:
                    forced.add(i)
                    packs.append(group)
            if packs:
                order = sorted(
                    (i for i in members if i not in forced),
                    key=self.masses.__getitem__,
                    reverse=True,
                )
                ceiling = size
                for neighbors in packs:
                    use = weight = charged = 0
                    for i in order:
                        if i in neighbors:
                            if charged == h:
                                continue
                            charged += 1
                        weight += self.masses[i]
                        use += 1
                        if use == cap - 1:
                            break
                    ceiling = min(ceiling, weight)
                return 0, ceiling
        if len(members) > cap:
            tops = sorted((self.masses[i] for i in members), reverse=True)
            size = sum(tops[: cap - 1])
        return 0, size

    def guaranteed(self, state):
        split = next(self.partition(state), None)
        if split is None:
            return None
        j, no, yes = split
        return [j, self.guaranteed(no), self.guaranteed(yes)]


def generate(problem, *, packing=True, limit=None, target=None):
    """Refine a shared ceiling. target is a deployed total out of 2n, if supplied."""
    n, b, columns = validate(problem)
    if type(packing) is not bool:
        raise ValueError("expected Boolean packing option")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("expected nonnegative expansion limit")
    if target is not None and (type(target) is not int or not 0 <= target <= 2 * n):
        raise ValueError("expected deployed row count")
    menus = [_Menu(c, n) for c in columns]
    cells, position = {}, {}
    history = []

    def cell(a, h, state):
        key = (a, h, state)
        if key not in cells:
            entry = _Node(*menus[a].start(state, h, packing))
            cells[key] = entry
            position[entry] = key
        return cells[key]

    joint = _Node(0, 2 * n)
    joint.splits = {}
    for j in range(len(columns[0])):
        joint.splits[j] = tuple(
            cell(a, b - 1, s)
            for a, menu in enumerate(menus)
            for s in (menu.full ^ menu.columns[j], menu.columns[j])
        )
    joint.refresh()
    initial = joint.hi

    def improve(node):
        if node.splits is None:
            a, h, s = position[node]
            history.append(node)
            node.splits = {
                j: (cell(a, h - 1, left), cell(a, h - 1, right))
                for j, left, right in menus[a].partition(s)
            }
            node.refresh()
            return
        node.refresh()
        if node.lo < node.hi:
            improve(node.frontier())
            node.refresh()

    while joint.lo < joint.hi and (limit is None or len(history) < limit):
        if target is not None and (target <= joint.lo or target > joint.hi):
            break
        improve(joint)

    def best(node):
        return max(node.splits, key=lambda j: sum(x.lo for x in node.splits[j]))

    def tree(node):
        if not node.lo:
            return None
        if node.splits is None:
            a, _, s = position[node]
            return menus[a].guaranteed(s)
        j = best(node)
        return [j, *map(tree, node.splits[j])]

    j = best(joint)
    p, q, r, s = map(tree, joint.splits[j])
    # Skip any subtree whose analytical ceiling was already sufficient.
    needed = set()

    def collect(node):
        if node in needed or node.hi == node.local:
            return
        needed.add(node)
        for branch in node.splits.values():
            for child in branch:
                collect(child)

    for branch in joint.splits.values():
        for child in branch:
            collect(child)
    expansion = [list(position[node]) for node in history if node in needed]
    proof = {"trees": [[j, p, q], [j, r, s]], "expand": expansion, "packing": packing}
    info = {
        "initial": initial,
        "lower": joint.lo,
        "upper": joint.hi,
        "generated": len(history),
        "visited": len(cells),
    }
    return proof, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem")
    parser.add_argument("paths")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity-only", action="store_true")
    parser.add_argument("--limit", type=int, help="maximum number of expanded states")
    parser.add_argument("--decide", action="store_true", help="stop once strict win is decided")
    args = parser.parse_args()
    task, paths = load(args.problem), load(args.paths)
    count = sum(score_deployment(task, paths)) if args.decide else None
    certificate, stats = generate(
        task, packing=not args.capacity_only, target=count, limit=args.limit
    )
    result = verdict(task, paths, certificate)
    args.output.write_text(json.dumps(certificate, separators=(",", ":")) + "\n", encoding="utf8")
    print(json.dumps({"search": stats, "result": result}, indent=2))
