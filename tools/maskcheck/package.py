"""Read public controllers only after the independent reference has been computed."""

import gc
import sys
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement

from probefork import (
    BlindEpisode,
    FeedbackEpisode,
    FeedbackOracle,
    ForecastInstrument,
    alias_pair,
    blind_action,
    feedback_action,
    feedback_value,
)
from probefork.disclosure import DisclosureDesign

from . import require, tables
from .direct import case_key, cases
from .mixture import build, formula
from .tags import prediction

VIEWS = ("raw", "mask", "counts", "known")
SIDES = ("left", "right")


def reorder(k, width, arms, alias):
    """Move context to low positions. The symbolic menu uses names in ordinary-site order."""
    e = 1 << (width - 1)
    low = (1 << (width - k)) - 1

    def convert(w):
        return (w & e) | ((w & low) << (k - 1)) | ((w & (e - 1)) >> (width - k))

    pairs = [tuple(map(convert, r)) for r in zip(*arms, strict=True)]
    if not alias:
        pairs.sort(key=lambda r: (r[0] % e, r[0] // e))
    return tuple(zip(*pairs, strict=True))


def reference(tables, width):
    for table in tables:
        require(table.m == width, "wrong number of tests")
        yield tuple(sum(b << j for j, b in enumerate(row)) for row in table.rows())


def extra_order(k, family, guarded):
    """At order seven the reference policy buys a prescribed high bit first."""
    _, _, (raw, other, a, b) = prediction(k, family, guarded)
    if family == "routing":
        surcharge = 140 if guarded else 256
        mask = other
    else:
        surcharge = 336 if guarded else 896
        mask = raw[0], raw[1] - surcharge
    raw = raw[0], raw[1] - surcharge
    return {
        key: [v[0], -v[1]]
        for key, v in zip(
            ("raw", "mask", "counts", "A", "B"), (raw, mask, other, a, b), strict=True
        )
    }


def replay(k, family, guarded, weight, totals):
    alias = family == "alias"
    width, arms = tables(k, family, guarded, weight)
    words = reorder(k, width, arms, alias)
    n = len(words[0])
    if alias:
        pair = alias_pair(k, weight, guarded=guarded)
        oracle = FeedbackOracle(*pair, classes=True)
    else:
        devices = tuple(ForecastInstrument(k, side, guarded, family) for side in SIDES)
        pair = tuple(m.explicit(limit=n) for m in devices)
        for model in devices:
            require(tuple(model.unrank(i) for i in range(n)) == words[0], "different names")
    require(tuple(reference(pair, width)) == words, "different public matrices")

    @cache
    def cell(side, history):
        arm = words[side]
        if history:
            j, bit = history[-1]
            prev = cell(side, history[:-1])[0]
            rows = tuple(i for i in prev if (arm[i] >> j) & 1 == bit)
        else:
            rows = tuple(range(n))
        require(rows, "unreachable response")
        ones = [sum((arm[i] >> j) & 1 for i in rows) for j in range(width)]
        mask = tuple(j for j, u in enumerate(ones) if 0 < u < len(rows))
        count = tuple((j, len(rows) - u, u) for j, u in enumerate(ones))
        return rows, mask, count

    def episode(side, row, view, decisions):
        if alias:
            trial = BlindEpisode(*pair, side, row, k + 1, view=view)
        else:
            trial = FeedbackEpisode(devices[side], words[0][row], view=view)
        history = ()
        messages = ()
        while True:
            state = trial.observe()
            _, mask, count = cell(side, history)
            available = tuple(j for j in range(width) if j not in dict(history))
            require(
                (state.history, state.available, state.view, state.remaining)
                == (history, available, view, k + 1 - len(history)),
                "history or allowed action differs",
            )
            if alias:
                msg = {
                    "known": (side,),
                    "raw": (),
                    "mask": mask,
                    "counts": tuple(v for _, lo, hi in count for v in (lo, hi)),
                }[view]
                messages += (msg,)
                require(
                    vars(state)
                    == {
                        "tables": pair,
                        "history": history,
                        "view": view,
                        "messages": messages,
                        "remaining": k + 1 - len(history),
                    },
                    "blind disclosure mismatch",
                )
                action = blind_action(state, oracle)
            else:
                counts = tuple(x for x in count if x[0] in available) if view == "counts" else ()
                require(
                    vars(state)
                    == {
                        "order": k,
                        "family": family,
                        "guarded": guarded,
                        "view": view,
                        "history": history,
                        "counts": counts,
                        "arm": SIDES[side] if view == "known" else None,
                        "informative": mask if view == "mask" else (),
                    },
                    "instrument disclosure mismatch",
                )
                action = feedback_action(state)
            require(action == decisions.setdefault(state, action), "nonpublic choice")
            if action is not None:
                require(action in available, "illegal action")
                bit = (words[side][row] >> action) & 1
                history += ((action, bit),)
            outcome = trial.step(action)
            if action is not None and len(history) < k + 1:
                require(outcome is None, "early reader feedback")
                continue
            require(outcome is not None and trial.observe().history == history, "missing report")
            proof, reward = outcome
            rows, splitters, _ = cell(side, history)
            verdict = (
                "unresolved" if splitters else ("identified" if len(rows) == 1 else "ambiguous")
            )
            require(proof.verdict == verdict, "wrong verdict")
            if alias:
                require(proof.candidates == rows, "wrong reported names")
            else:
                require(proof.size == len(rows), "wrong reported size")
                require(set(proof.witnesses) <= {words[0][i] for i in rows}, "impossible witness")
            require(
                reward.valid
                and not reward.unjustified
                and (reward.reward, reward.spent) == (int(not splitters), len(history)),
                "reader score",
            )
            return reward.reward, reward.spent

    record = {"episodes": 0, "public_states": 0, "totals": {}}
    for view in VIEWS:
        expected = totals.get(view)
        if view == "known":
            expected = [x + y for x, y in zip(totals["A"], totals["B"], strict=True)]
        value = (
            oracle.value(k + 1, view)
            if alias
            else feedback_value(k, view, family=family, guarded=guarded)
        )
        require([value.solved, -value.neg_cost] == expected, ("oracle", view, value, expected))
        decisions = {}
        runs = [episode(side, i, view, decisions) for side in range(2) for i in range(n)]
        actual = list(map(sum, zip(*runs, strict=True)))
        require(actual == expected, ("trajectory totals", view, actual, expected))
        record["episodes"] += len(runs)
        record["public_states"] += len(decisions)
        record["totals"][view] = actual
    cell.cache_clear()
    return record


def designs():
    """Rebuild all targets from exact gains. Use no package distance calculation."""
    count = 0
    cases = {}
    for guarded, first in ((False, 2), (True, 5)):
        for t in range(first, 25):
            members = {}
            for b, d in combinations_with_replacement(range(5 if guarded else -1, t + 1), 2):
                model = DisclosureDesign(t + 1, b, d, guarded)
                n, r, m, c = formula(t, b, d, guarded)
                gains = Fraction(m - r, 2 * n), Fraction(c - m, 2 * n)
                require(
                    model.n == n
                    and model.budget == t + 2
                    and model.gains == gains
                    and model.successes == dict(zip(VIEWS, (r, m, c, c), strict=True)),
                    "disclosure design totals",
                )
                members[b, d] = gains
                count += 1
            if t not in (2, 5, 8, 24):
                continue
            for x, y in (
                (0, 0),
                (Fraction(1, 2), 0),
                (0, Fraction(1, 8)),
                (Fraction(1, 5), Fraction(1, 20)),
            ):

                def distance(key, x=x, y=y, members=members):
                    u, v = members[key]
                    return (x - u) ** 2 + (y - v) ** 2, key

                expected = min(members, key=distance)
                actual = DisclosureDesign.nearest(t + 1, x, y, guarded=guarded)
                require(
                    (actual.balance, actual.routing) == expected, "nonminimal disclosure design"
                )
                cases[f"{t}-{int(guarded)}-{x}-{y}"] = list(expected)

    matrices = {}
    for t, b, d, guard in (
        (2, 0, 1, False),
        (3, 1, 1, False),
        (5, 5, 5, True),
        (7, 5, 6, True),
        (8, 5, 7, True),
    ):
        width, arms = build(t, b, d, guard)
        words = reorder(t + 1, width, arms, True)
        expected = Counter(zip(*words, strict=True))
        model = DisclosureDesign(t + 1, b, d, guard)
        pair = model.tables()
        got = Counter(zip(*reference(pair, width), strict=True))
        require(got == expected, "physical design table")
        if t == 2:
            for medium in ("grating", "circuit"):
                panels = model.panels(medium)
                require(tuple(p.compile() for p in panels) == pair, "compiled response")
                require(
                    all(
                        p.read(i, j) == a.read(i, j)
                        for p, a in zip(panels, pair, strict=True)
                        for i in range(a.n)
                        for j in range(width)
                    ),
                    "physical response",
                )
        matrices[f"{t}-{b}-{d}"] = sum(expected.values())
    return {"pairs": count, "nearest": cases, "matrices": matrices}


def compare(finite, aliases):
    result = {}
    extras = [(7, f, g, 1) for f in ("balance", "routing") for g in (True, False)]
    for args in [*cases(), *extras]:
        k, family, guarded, _ = args
        if k < 3 and family != "alias":
            continue  # The symbolic instrument starts at order three.
        key = case_key(*args)
        print(f"Replaying {key}", file=sys.stderr, flush=True)
        totals = extra_order(k, family, guarded) if k == 7 else finite[key]["totals"]
        result[key] = replay(*args, totals)
        gc.collect()
    for k, weight in ((4, 1), (4, 2), (5, 2)):
        key = case_key(k, "alias", True, weight)
        print(f"Replaying {key}", file=sys.stderr, flush=True)
        totals = aliases[f"guard-{k}-W{weight}"]["totals"]
        result[key] = replay(k, "alias", True, weight, totals)
        gc.collect()
    return {"episodes": result, "designs": designs()}
