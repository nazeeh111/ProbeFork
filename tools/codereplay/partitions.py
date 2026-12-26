"""Solve simultaneous coding by enumerating per-field colorings in bit-budget order."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from .tables import axes, grid, require
from .trees import optimum, replay, unrank

TASKS = ("count", "value", "openings", "policy", "joint")


@lru_cache(maxsize=128)
def partitions(size, blocks):
    """Restricted growth strings with exactly 'blocks' nonempty colors."""

    def extend(prefix, used):
        if len(prefix) == size:
            if used == blocks:
                yield prefix
            return
        if size - len(prefix) + used < blocks:
            return
        for color in range(min(blocks, used + 1)):
            yield from extend((*prefix, color), max(used, color + 1))

    return tuple(extend((), 0))


def numeric(task, opt):
    if task == "count":
        return opt.best[0]
    if task == "value":
        return opt.best
    if task == "openings":
        return opt.forced
    if task == "joint":
        return opt.best, opt.forced
    require(task == "policy", "task")
    return None


@dataclass(frozen=True)
class Encoder:
    index: int
    prices: int
    assignment: tuple[tuple[int, int], ...]
    outputs: tuple[int, ...]


def colorings(index, data, edges):
    """Each edge forces distinct colors for its two local table states."""
    levels = sorted(set(data))
    choices = []
    for bits in range(len(levels).bit_length() + 1):
        count = min(1 << bits, len(levels))
        for colors in partitions(len(levels), count):
            mapping = dict(zip(levels, colors, strict=True))
            if any(mapping[a] == mapping[b] for a, b in edges):
                continue
            choices.append(
                Encoder(index, bits, tuple(mapping.items()), tuple(mapping[v] for v in data))
            )
        if count == len(levels):
            break
    return tuple(choices)


def codes(groups, budget):
    # At each price, try all local assignments including unused fields.
    mandatory = sum(group[0].prices for group in groups)

    def walk(pos, extra, seq):
        if pos == len(groups):
            if extra == 0:
                yield seq
            return
        group = groups[pos]
        for item in group:
            cost = item.prices - group[0].prices
            if cost > extra:
                break
            yield from walk(pos + 1, extra - cost, seq + (item,) if item.prices else seq)

    yield from walk(0, budget - mandatory, ())


def accepted(numeric_answers, opts, code, policy):
    """The whole transcript class must have an executable common policy."""
    groups = {}
    for i, value in enumerate(numeric_answers):
        key = tuple(e.outputs[i] for e in code)
        if key not in groups:
            groups[key] = [value, opts[i].trees if policy else 0]
            continue
        rec = groups[key]
        if rec[0] != value:
            return None
        if policy:
            rec[1] &= opts[i].trees
            if not rec[1]:
                return None
    return groups


class Family:
    """One public report and the complete solver list it allows."""

    def __init__(self, m, supports):
        require(supports, "empty family")
        self.m = m
        self.supports = tuple(supports)
        self.triples = axes(m, 3)
        self.targets = tuple(optimum(m, t) for t in supports)
        # n111 fixes every entry of the triple given the common pair counts.
        # Verify that fact and the resulting control languages explicitly.
        full = [tuple(grid(t, js) for js in self.triples) for t in supports]
        self.keys = tuple(tuple(g[-1] for g in row) for row in full)
        seen = {}
        for i, key in enumerate(self.keys):
            prev = seen.setdefault(key, i)
            require(full[prev] == full[i], "111 collision")
            require(self.targets[prev] == self.targets[i], "policy collision")
        self.unique = tuple(seen.values())
        self.features = tuple(seen)
        self.opts = tuple(self.targets[i] for i in self.unique)

        self.variables = {}
        self.singles = {}
        for j in range(len(self.triples)):
            data = tuple(row[j] for row in self.features)
            if len(set(data)) <= 1:
                continue
            self.variables[j] = data
            same = {}
            for i, row in enumerate(self.features):
                same.setdefault(row[:j] + row[j + 1 :], []).append(i)
            self.singles[j] = [pair for g in same.values() for pair in combinations(g, 2)]

    def _eligible(self, numeric_answers, policy):
        fields, witnesses = [], []
        for j, data in self.variables.items():
            edges = {}
            for a, b in self.singles[j]:
                if numeric_answers[a] != numeric_answers[b] or (
                    policy and not self.opts[a].trees & self.opts[b].trees
                ):
                    levels = tuple(sorted((data[a], data[b])))
                    edges.setdefault(levels, (self.unique[a], self.unique[b]))
            choices = colorings(j, data, tuple(edges))
            fields.append(choices)
            if edges:
                witnesses.append(
                    {
                        "batch": list(self.triples[j]),
                        "bits": choices[0].prices,
                        "edges": [[x, y, a, b] for (x, y), (a, b) in sorted(edges.items())],
                    }
                )
        return fields, witnesses

    def solve(self, task, details=False):
        policy = task in ("joint", "policy")
        targets = [numeric(task, opt) for opt in self.opts]
        fields, witnesses = self._eligible(targets, policy)
        bound = sum(group[0].prices for group in fields)
        maximum = sum(group[-1].prices for group in fields)
        tried = 0
        for cost in range(bound, maximum + 1):
            for code in codes(fields, cost):
                tried += 1
                valid = accepted(targets, self.opts, code, policy)
                if valid is None:
                    continue
                used = self.check(code, task, valid)
                result = {
                    "bits": cost,
                    "local_bound": bound,
                    "attempts": tried,
                    "messages": len(valid),
                }
                if details:
                    result.update(
                        encoders=[
                            {
                                "batch": list(self.triples[e.index]),
                                "bits": e.prices,
                                "symbols": [[k, v] for k, v in e.assignment],
                            }
                            for e in code
                        ],
                        local_witnesses=witnesses,
                        tree_by_message=used,
                    )
                return result
        raise ValueError("no code even with all fields revealed")

    def check(self, code, task, valid):
        """Run the selected code on every support including duplicate decision views."""
        used = {}
        for key, words, opt in zip(self.keys, self.supports, self.targets, strict=True):
            msg = tuple(dict(e.assignment)[key[e.index]] for e in code)
            value, trees = valid[msg]
            require(numeric(task, opt) == value, "incorrect value")
            if task in ("joint", "policy"):
                tree_id = (trees & -trees).bit_length() - 1
                require(tree_id >= 0 and (opt.trees >> tree_id) & 1, "infeasible policy")
                require(replay(self.m, words, unrank(self.m, tree_id)) == opt.best, "tree failed")
                used[
                    "".join(format(v, f"0{e.prices}b") for v, e in zip(msg, code, strict=True))
                ] = tree_id
        return used
