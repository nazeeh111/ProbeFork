"""Literal policy counts, trial replay and corruption tests on training systems."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import cache
from itertools import product

from .inputs import require, rows, views
from .physical import inspect
from .planner import fixed, geometry, optimal


def all_outcomes(arms, width=7, budget=3):
    """Tabulate every policy, retaining each outcome's exact frequency.

    Stop is a separate decision, and even the action on an unreachable
    branch is specified. Multiplicity checks the enumeration, never the
    statistical sample size.
    """
    obs = {
        (s, i): tuple(word >> j & 1 for j in range(width))
        for s, table in enumerate(arms)
        for i, word in enumerate(table)
    }

    @cache
    def visit(names, available, left):
        eligible = {i for _, i in names}
        words = {obs[z] for z in names}
        by_arm = Counter(s for s, _ in names)
        assisted = list(by_arm.values()).count(1)
        public = len(names) * int(len(eligible) == 1)
        complete = len(names) * int(len(words) == 1)
        result = Counter({(public, assisted, complete, 0): 1})
        if left:
            for j in available:
                children = [
                    visit(
                        tuple(z for z in names if obs[z][j] == val),
                        available - {j},
                        left - 1,
                    )
                    for val in (0, 1)
                ]
                for (u, a), (v, b) in product(children[0].items(), children[1].items()):
                    result[
                        u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3] + len(names)
                    ] += a * b
        return result

    entries = visit(tuple(obs), frozenset(range(width)), budget)
    visit.cache_clear()
    total = 1
    for choices in range(width - budget + 1, width + 1):
        total = 1 + choices * total**2
    require(entries.total() == total, "omitted policies")
    return entries


def tabulate(entries):
    out = {}
    for i, key in enumerate(("specimen", "assisted", "joint")):
        count = max(row[i] for row in entries)
        price = min(row[-1] for row in entries if row[i] == count)
        out[key] = count
        out[key + "_cost"] = price
    best = [row for row in entries if row[1] == out["assisted"]]
    cheap = [row for row in best if row[-1] == out["assisted_cost"]]
    out.update(
        low=min(row[0] for row in best),
        high=max(row[0] for row in best),
        cheap_low=min(row[0] for row in cheap),
        cheap_high=max(row[0] for row in cheap),
    )
    return out


def check_table(arms, width=7, budget=3):
    """Independent cross-check of scores and both sets of extrema."""
    entries = all_outcomes(arms, width, budget)
    observed = tabulate(entries)
    known_count = known_spend = 0
    for arm in arms:
        one = tabulate(all_outcomes((arm,), width, budget))
        known_count += one["specimen"]
        known_spend += one["specimen_cost"]
    observed.update(known=known_count, known_cost=known_spend)
    expected = optimal(arms, width, budget)
    full = expected.pop("full_specimen")
    require(observed == expected, "policy enumeration", observed, expected)
    return dict(
        id_after_all=full, outcomes=len(entries), programs=entries.total(), **observed
    )


def consumer(record):
    """Exercise the shipped oracles and both implementations of the truth model."""
    from probefork import Family, UnknownEpisode, UnknownOracle, verify

    family = Family.from_dict(record["family"])
    panels = family.left, family.right
    tables = tuple(p.compile() for p in panels)
    want = optimal(views(record))
    checks = 0
    for task in ("specimen", "assisted", "joint"):
        planner = UnknownOracle(tables, target=task)
        value = planner.value(3)
        require(
            (value.solved, -value.neg_cost) == (want[task], want[task + "_cost"]),
            "package value mismatch",
        )
        spend = count = 0
        for s, i in product(range(2), range(16)):
            game = UnknownEpisode(panels, s, i, 3, target=task)
            obs = game.observe()
            while (action := planner.choose(obs.remaining, obs.live)) is not None:
                obs = game.measure(action)
            proof = obs.prove()
            require(verify(obs.table, obs.history, proof, budget=3), "rejected report")
            actual = game.submit(proof)
            require(actual.valid, "incorrect report")
            spend += actual.spent
            count += actual.reward
            checks += 1
        require(
            (count, spend) == (want[task], want[task + "_cost"]), "public execution"
        )
    return checks


def reject(reason, call):
    try:
        call()
    except ValueError as error:
        require(reason in error.args, "wrong rejection", reason, error.args)
        return reason
    raise AssertionError("unexpected acceptance", reason)


def controls():
    """Prices, full-meter assessments and negative examples on training data."""
    records = rows("train")[:8]
    programs, replayed = 0, 0
    examples = []
    for r in records:
        arms = views(r)
        exact = check_table(arms)
        programs += exact["programs"]
        replayed += consumer(r)
        examples.append(
            dict(
                id=r["id"],
                values=exact,
                fixed=fixed(arms),
                geometry=geometry(arms, r["family"]["slot"]),
            )
        )
    bad = []
    sample = records[0]
    slot = sample["family"]["slot"]
    a = deepcopy(sample)
    a["columns"]["left"][slot] ^= 1
    bad.append(reject("response changed", lambda: inspect(a)))
    b = deepcopy(sample)
    b["columns"]["right"][(slot + 1) % 7] ^= 1
    bad.append(reject("changed a shared response", lambda: inspect(b)))
    c = deepcopy(sample)
    c["family"]["arms"]["right"][1] ^= 1
    bad.append(reject("response changed", lambda: inspect(c)))
    d = deepcopy(sample)
    d["invariants"]["base"] = d["invariants"]["left"]
    bad.append(reject("response signature", lambda: inspect(d)))
    bad.append(
        reject(
            "multiple sensor changes", lambda: geometry(views(sample), (slot + 1) % 7)
        )
    )
    bad.append(
        reject("unequal refinements by name", lambda: geometry(((0, 1), (0, 0)), 0))
    )
    return dict(
        records=examples,
        complete_programs=programs,
        physical_replays=replayed,
        rejected=bad,
    )
