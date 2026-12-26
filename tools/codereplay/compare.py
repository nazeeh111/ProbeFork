"""Check released support lists, encoded answers and infeasible groups."""

from __future__ import annotations

from functools import cache, lru_cache

from .partitions import TASKS, colorings, numeric
from .tables import axes, grid, require
from .trees import replay, unrank


def pattern(t):
    return sum(1 << i for i, n in enumerate(t) if n == 1)


@lru_cache(maxsize=16384)
def field_cost(table, cap, r):
    if r == 2 or not pattern(table):
        return 0

    def summary(v):
        winners = [i for i, count in enumerate(v) if count == 1]
        return tuple(grid(winners, keep) for keep in axes(3, r))

    report = summary(table)
    choices = set()
    for d in range(-cap, cap + 1):
        other = tuple(n + (d if i.bit_count() % 2 else -d) for i, n in enumerate(table))
        if min(other) >= 0 and max(other) <= cap and summary(other) == report:
            choices.add(pattern(other))
    require(choices, "missing original pattern")
    return (len(choices) - 1).bit_length()


def signature(family, r):
    base = [grid(family.supports[0], batch) for batch in family.triples]
    naive = sum(field_cost(g, 1 << (family.m - 3), r) for g in base)
    signatures = {
        tuple(pattern(grid(t, batch)) for batch in family.triples) if r < 2 else ()
        for t in family.supports
    }
    return naive, len(signatures)


def incompatible(opts, task):
    if len({numeric(task, o) for o in opts}) != 1:
        return True
    if task in ("policy", "joint"):
        common = opts[0].trees
        for o in opts[1:]:
            common &= o.trees
        return common == 0
    return False


def shorter(groups, keys, cost):
    """Could fewer bits distinguish every listed group? Try each field once."""
    if cost == 0:
        return False
    if not groups:
        return True
    offers = []
    for j, field in enumerate(zip(*keys, strict=True)):
        if len(set(field)) == 1:
            continue
        prices = {}
        for item in colorings(j, field, ()):
            hit = sum(
                1 << k
                for k, members in enumerate(groups)
                if len({item.outputs[i] for i in members}) > 1
            )
            prices.setdefault(hit, item.prices)
        if len(prices) > 1:
            offers.append(tuple(prices.items()))
    need = (1 << len(groups)) - 1
    suffix = [0] * (len(offers) + 1)
    for i in reversed(range(len(offers))):
        suffix[i] = suffix[i + 1]
        for hit, _ in offers[i]:
            suffix[i] |= hit

    @cache
    def possible(i, remaining, bits):
        if not remaining:
            return True
        if bits == 0 or remaining & ~suffix[i]:
            return False
        return any(
            fee <= bits and possible(i + 1, remaining & ~hit, bits - fee) for hit, fee in offers[i]
        )

    return possible(0, need, cost - 1)


def value(v):
    return dict(solved=v[0], neg_cost=v[1])


def check_program(family, record, task, full):
    policy = task in ("joint", "policy")
    program = record["codes"][task] if full else None
    questions = program["questions"] if full else record["joint"]
    if task == "joint":
        require(questions == record["joint"], "joint code mismatch")
    require(record["bits"][task] == len(questions), "wrong message length")
    asks = []
    for item in questions:
        batch, yes = tuple(item["batch"]), item["yes"]
        require(batch in family.triples and all(type(k) is int for k in yes), "question")
        mask = sum(1 << j for j in batch)
        asks.append((mask, yes))

    words = {}
    for i, t in enumerate(family.supports):
        msg = tuple(int(sum(not x & mask for x in t) in yes) for mask, yes in asks)
        words.setdefault(msg, []).append(i)
    if full:
        answers = {tuple(bits): target for bits, target in program["answers"]}
        require(
            len(answers) == len(program["answers"]) and answers.keys() == words.keys(),
            "invalid messages",
        )
    for msg, members in words.items():
        opts = [family.targets[i] for i in members]
        require(not incompatible(opts, task), "invalid group", task, msg)
        if full:
            ans = answers[msg]
            target = opts[0]
            require(
                ans["count"] == (target.best[0] if task in ("joint", "count") else None),
                "incorrect count",
            )
            require(
                ans["value"] == (value(target.best) if task in ("joint", "value") else None),
                "incorrect price",
            )
            planned = [value(v) for v in target.forced] if task in ("joint", "openings") else None
            require(ans["openings"] == planned, "incorrect opening")
            require((ans["tree"] is not None) == policy, "policy missing")
        if policy:
            if full:
                tree = answers[msg]["tree"]
            else:
                common = opts[0].trees
                for opt in opts[1:]:
                    common &= opt.trees
                tree = unrank(family.m, (common & -common).bit_length() - 1)
            for i in members:
                actual = replay(family.m, family.supports[i], tree)
                require(actual == family.targets[i].best, "invalid deployed tree")


def support_id(t):
    return sum(1 << word for word in t)


def check(family, r, record, prices, full):
    require(record["bits"] == prices, "wrong optimum", prices, record["bits"])
    require(record["tables"] == len(family.unique), "wrong triple count")
    require(record["counts"] == sorted({o.best[0] for o in family.targets}), "wrong score set")
    require(record["openings"] == len({o.forced for o in family.targets}), "wrong vector count")
    require((record["naive"], record["signatures"]) == signature(family, r), "decoder audit")
    ordering = sorted(range(len(family.supports)), key=lambda i: support_id(family.supports[i]))
    ids = [format(support_id(family.supports[i]), "x") for i in ordering]
    require(record["supports"] == ids, "different completion set")
    require(not (record["obstructions"].keys() - set(TASKS)), "unknown obstruction")
    for task in TASKS:
        witnesses = []
        for group in record["obstructions"].get(task, []):
            require(
                len(set(group)) == len(group) >= 2
                and all(type(i) is int and 0 <= i < len(ids) for i in group),
                "group index",
            )
            indices = tuple(ordering[i] for i in group)
            require(incompatible([family.targets[i] for i in indices], task), "compatible witness")
            witnesses.append(indices)
        require(not shorter(witnesses, family.keys, prices[task]), "weak certificate", task)
        if full or task == "joint":
            check_program(family, record, task, full)
