"""Check the large prefix policy against finite residual tables and closed ranks."""

from __future__ import annotations

from probefork import FeedbackEpisode, ForecastInstrument, feedback_action, feedback_value

from . import ARMS, VIEWS, rejects, require
from .recurrence import prefix_penalty
from .recurrence import totals as closed_values
from .tree import Exact
from .verify import final_report


def at(k, guarded, i):
    """Map an integer rank to the three words, with the ordinary site sorted first."""
    L = 1 << (k - 1)
    high = L << (2 + 2 * guarded)
    change = True
    if i < 2 * L:
        site, bit = divmod(i, 2)
    elif i < 4 * L:
        code, c = divmod(i - L, L)
        site = code * L + c
        bit = (code - 1) ^ (c.bit_count() & 1)
    else:
        require(guarded and i < 4 * L + 8, "invalid rank")
        j = i - 4 * L
        if j < 4:
            site, bit = 4 * L + j // 2, j % 2
            change = False
        elif j < 6:
            site, bit = 5 * L + 2, j % 2
        else:
            site, bit = 12 * L + j - 6, 0
            change = False
    return site + bit * high, site + (bit ^ change) * high, site


def initial(k, guarded, side, history, width):
    """Forecasts during the mandatory prefix. Every core context has four names."""
    core = 1 << (k + 1 - len(history))
    extra = []
    if guarded and not any(x for _, x in history):
        start = 1 << (k + 1)
        extra = [at(k, guarded, j)[side] for j in range(start, start + 8)]
    counts = []
    for j in range(width):
        if j in dict(history):
            continue
        ones = core // 2 if j < k - 1 or j == width - 1 else (core // 4 if j <= k else 0)
        ones += sum(w >> j & 1 for w in extra)
        counts.append((j, core + len(extra) - ones, ones))
    return tuple(counts)


def run_one(model, name, word, view, side, refs):
    """Map the remaining physical tests to the order-six reference instrument."""
    k = model.order
    prefix = tuple(range(5, k - 1))
    high = sum((word >> j) & 1 for j in prefix)
    use_guard = model.guarded and high == 0
    ref = refs[use_guard]
    axes = (*range(5), *range(k - 1, k + 1 + 2 * use_guard), model.e)
    x = y = ref.all
    history = ()
    game = FeedbackEpisode(model, name, view=view)
    while True:
        obs = game.observe()
        require(
            obs.history == history and obs.arm == (model.arm if view == "known" else None),
            "transcript or arm disclosure",
        )
        h = k + 1 - len(history)
        menu = ()
        if len(history) < len(prefix):
            chosen = prefix[len(history)]
            if view == "counts":
                menu = initial(k, model.guarded, side, history, model.m)
        else:
            local = ref.choose(view, side, x, y, h)
            chosen = None if local is None else axes[local]
            if view == "counts":
                used = dict(history)
                live = (x, y)[side]
                n = live.bit_count()
                offers = []
                for j in range(model.m):
                    if j in used:
                        continue
                    ones = 0
                    if j in axes:
                        ones = (live & ref.columns[side][axes.index(j)]).bit_count()
                        if j == model.e and high % 2:
                            ones = n - ones
                    offers.append((j, n - ones, ones))
                menu = tuple(offers)
        require(feedback_action(obs) == chosen and obs.counts == menu, "large decision", view, k)
        if chosen is not None:
            bit = word >> chosen & 1
            if len(history) >= len(prefix):
                x, y = ref.follow(
                    x, y, axes.index(chosen), bit ^ int(chosen == model.e and high % 2)
                )
            history += ((chosen, bit),)
        outcome = game.step(chosen)
        if chosen is not None and h > 1:
            require(outcome is None, "early disclosure")
            continue
        proof, score = outcome
        require(game.observe().history == history, "final reading")
        final_report(model, history, proof, score, (x, y)[side].bit_count(), None)
        return score.reward


def run():
    refs = {g: Exact(6, g) for g in (False, True)}
    totals = {g: r.values() for g, r in refs.items()}
    result = {}
    for guarded in (False, True):
        for k in (7, 34, 68):
            L = 1 << (k - 1)
            n = 4 * L + 8 * guarded
            prefix = k - 6
            report = {"names": n, "prefix": prefix, "episodes": 0}
            prediction = closed_values(k, guarded)
            for view in VIEWS:
                repeats = (1 << prefix) - 1
                count, cost = [
                    a + repeats * z
                    for a, z in zip(totals[guarded][view], totals[False][view], strict=True)
                ]
                cost += 2 * n * prefix
                public = feedback_value(k, view, guarded=guarded)
                require((count, cost) == (public.solved, -public.neg_cost), "prefix value")
                expected, minimum = prediction[view]
                extra = prefix_penalty(k, guarded) if view == "raw" else 0
                require(count == expected and cost == minimum + extra, "closed form")
                report[view] = [count, cost]
            if k == 7:
                unrestricted = Exact(k, guarded)
                best = unrestricted.values()
                require({"rows": n, **best} == prediction, "unrestricted order seven")
                for view in VIEWS:
                    require(
                        best[view][0] == report[view][0] and best[view][1] <= report[view][1],
                        "prefix loss",
                    )
                report["unrestricted"] = best
                unrestricted.clear()
            chosen = {0, 2, 65, 2 * L, 2 * L + 32, 3 * L + 1, 4 * L - 1, n - 1}
            if guarded:
                chosen.update(range(4 * L, n))
            for side, arm in enumerate(ARMS):
                model = ForecastInstrument(k, arm, guarded)
                require(model.n == n, "wrong population")
                rejects(model.unrank, n)
                if k > 7:
                    rejects(model.explicit)
                for rank in sorted(chosen):
                    truth = at(k, guarded, rank)
                    name = truth[0]
                    require(
                        model.unrank(rank) == name and model.word(name) == truth[side],
                        "wrong large name or reading",
                    )
                    if arm == "base":
                        continue
                    for view in VIEWS:
                        run_one(model, name, truth[side], view, side, refs)
                        report["episodes"] += 1
            result[f"{'guarded' if guarded else 'core'}-{k}"] = report
    for ref in refs.values():
        ref.clear()
    return result
