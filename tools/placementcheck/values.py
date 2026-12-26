"""Per-device attainable scores, tie counts, prices and information limits."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import ceil, comb, floor

from .data import counter, digest
from .forest import census, certificates, fixed, known, require, word_table
from .geometry import check, restrictions


def disclosure(tab, informed, common, delta):
    """Repeated use with public success feedback, fresh specimen and fixed arrangement."""
    utility = sorted({(a + b, d) for a, b, d in tab}, reverse=True)
    frontier = []
    for c, d in utility:
        if not frontier or d > frontier[-1][1]:
            frontier.append((c, d))
    maximum = max(d for c, d in utility if c == common)
    minimum = min(d for c, d in utility if c == common)
    require(maximum == frontier[0][1] and frontier[-1][1] > 0, "disclosure frontier")
    gap = informed - common
    require(1 <= gap <= 4 - delta, "unattainable shared-tree loss")
    bound = Fraction(4 - delta, 8)
    # Regret units are 64 times the expected loss in identifications.
    regret = Fraction()
    for visits in range(1, 9):
        regret = min(informed - c + (32 - d) * regret / 32 for c, d in frontier)
        require(regret / 64 <= bound * (1 - Fraction(7, 8) ** visits), "finite-horizon bound")
    asymptote = min(Fraction(informed - c, 2 * d) for c, d in frontier if d > 0)
    require(
        Fraction(gap, 64) <= regret / 64 <= asymptote <= bound,
        "repeated-use limit",
    )
    return dict(
        frontier=frontier,
        blind_disclosure=(minimum, maximum),
        eight_visit_loss=str(regret / 64),
        limiting_loss=str(asymptote),
    )


def activation(raw):
    """First horizon at which disclosure can or must be attempted at visit one."""
    facts = raw["feedback"]
    common = raw["ceilings"]["common"].wins
    gap = raw["pooled"].wins - common
    minimum, maximum = facts["blind_disclosure"]
    if minimum > 0:
        return 1, 1
    # Until a revealing action is optimal, n visits cost n*gap/64.
    threshold = min(Fraction(32 * (common - c), gap * d) for c, d in facts["frontier"] if d)
    can, must = 1 + ceil(threshold), 2 + floor(threshold)
    require((maximum > 0) == (can == 1) and can <= 17 and must <= 18, "disclosure timing")
    if maximum == 0:
        delta = abs(raw["optimal"][0].wins - raw["optimal"][1].wins)
        require(gap + delta == 2 and threshold <= Fraction(16, gap), "silent optimum")
    return can, must


def analyze(row):
    arms = tuple(word_table(row["columns"][key]) for key in "xyz")
    e = row["placement"]["slot"]
    levels, schedules, forced = certificates(arms, e)
    root = levels[0][0, 0]
    info = check(arms, e, levels)
    k = info["separators"]
    require(info["distinct_cells"][-1] == 4 * (comb(6, 2) - comb(6 - k, 2)), "three-test identity")
    limits, required = restrictions(levels, schedules, forced, e)
    tab = census(levels)
    opts = root.opts
    q = [[p.wins for p in side] for side in forced]
    require(q == row["forced"], "saved count after forced opening")
    require(max(abs(x - y) for x, y in zip(*q, strict=True)) <= 4, "opening contrast")
    separate = root.separate.wins
    require(separate > opts["first"].wins, "shared best opening")
    require(opts["common"].wins >= schedules[0][0].wins * 2, "no-E bound")
    fixed_a, fixed_b, blind_fixed = fixed(arms)
    require(
        blind_fixed <= opts["common"].wins
        and fixed_a <= root.values[0].wins
        and fixed_b <= root.values[1].wins,
        "batch advantage",
    )
    informed = known(arms)
    require(
        informed[0] >= opts["assisted"].wins >= max(x.wins for x in root.values),
        "privilege hierarchy",
    )
    delta = abs(root.values[0].wins - root.values[1].wins)
    observed = disclosure(tab, separate, opts["common"].wins, delta)
    prices = {
        name: opts[name]
        for name in ("first", "features", "second", "common", "assisted", "joint", "reveal")
    }
    return dict(
        id=row["id"],
        forced=forced,
        optimal=root.values,
        pooled=root.separate,
        ceilings=prices,
        known=informed,
        fixed=[fixed_a, fixed_b, blind_fixed],
        exposure=limits,
        optional=schedules[:4],
        mandatory=required,
        geometry=info,
        policies=root.total,
        inventory=digest(sorted((*k, v) for k, v in tab.items())),
        feedback=observed,
    )


def summarize(records):
    counts, spend, strict = Counter(), Counter(), Counter()
    hist = {
        k: []
        for k in (
            "first",
            "features",
            "second",
            "common",
            "separators",
            "reveal",
            "limiting_loss",
            "reveal_possible_from",
            "reveal_required_from",
            "optimal_firsts",
            "optimal_opening_gap",
        )
    }
    for raw in records:
        prices = raw["ceilings"]
        informed = raw["pooled"].wins
        gap = informed - prices["first"].wins
        for key, v in (*prices.items(), ("pooled", raw["pooled"])):
            counts[key] += v.wins
            spend[key] += v.spend
        for key in ("first", "features", "second", "common"):
            hist[key].append(informed - prices[key].wins)
        hist["separators"].append(raw["geometry"]["separators"])
        hist["reveal"].append(prices["reveal"].wins)
        hist["limiting_loss"].append(raw["feedback"]["limiting_loss"])
        can, must = activation(raw)
        hist["reveal_possible_from"].append(can)
        hist["reveal_required_from"].append(must)
        u, v = raw["feedback"]["blind_disclosure"]
        strict.update(
            downstream_loss_after_root=prices["first"].wins > prices["common"].wins,
            feature_loss_after_root=prices["first"].wins > prices["features"].wins,
            feature_value_after_root=prices["features"].wins > prices["common"].wins,
            full_adaptivity=raw["fixed"][0] + raw["fixed"][1] < informed,
            e_necessary_both=min(x[0] for x in raw["exposure"]) > 0,
            blind_can_hide=(u == 0),
            blind_must_hide=(v == 0),
            blind_can_disclose=(v > 0),
            blind_disclosure_varies=(u != v),
            one_sided_optima=raw["optimal"][0].wins != raw["optimal"][1].wins,
            gap_three_or_four=gap >= 3,
        )
        counts.update(
            known=raw["known"][0],
            full=raw["geometry"]["full"],
            fixed=raw["fixed"][0] + raw["fixed"][1],
            common_fixed=raw["fixed"][2],
        )
        spend.update(known=raw["known"][1])
        for s in (0, 1):
            optimum = raw["optimal"][s]
            q = raw["forced"][s]
            hist["optimal_firsts"].append(sum(p.wins == optimum.wins for p in q))
            hist["optimal_opening_gap"].append(
                optimum.wins - max(p.wins for p in q if p.wins < optimum.wins)
            )
            for i, name in enumerate(("never", "first_only", "second_only", "third_only")):
                p = raw["optional"][i][s]
                counts[name] += p.wins
                spend[name] += p.spend
            for i, name in enumerate(("always_first", "always_second", "always_third")):
                a, b = raw["mandatory"][i][s]
                counts[name] += a
                spend[name] += b
            lo, hi, cl, ch = raw["exposure"][s]
            strict.update(
                e_necessary=lo > 0,
                e_first_optimal=hi == 32,
                e_only_on_some_paths=0 < lo and hi < 32,
                e_changes_with_tie=lo < hi,
                e_changes_with_price=(lo, hi) != (cl, ch),
                adaptivity_gain=raw["fixed"][s] < optimum.wins,
                value_before_third=raw["optional"][3][s].wins < optimum.wins,
            )
    return dict(
        systems=len(records),
        pooled_worlds=64 * len(records),
        policies=sum(r["policies"] for r in records),
        digest=digest(records),
        wins=dict(counts),
        cost=dict(spend),
        strict=dict(strict),
        histograms={k: counter(v) for k, v in hist.items()},
    )
