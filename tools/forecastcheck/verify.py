"""Check the public model and controller against the separate joint recursion."""

from __future__ import annotations

from dataclasses import replace

from probefork import FeedbackEpisode, ForecastInstrument, feedback_action, feedback_value

from . import ARMS, VIEWS, fixed, rejects, require
from .recurrence import totals as closed_values
from .tree import Exact


def measurements(columns, live, used):
    n = live.bit_count()
    return tuple(
        (j, n - (live & col).bit_count(), (live & col).bit_count())
        for j, col in enumerate(columns)
        if j not in used
    )


def final_report(model, history, proof, score, size, names):
    require(score.valid and score.spent == len(history), "episode cost")
    require(score.reward == int(size == 1) and not score.unjustified, "reward")
    require(
        proof.size == size and proof.verdict == ("identified" if size == 1 else "unresolved"),
        "terminal class",
    )
    require(model.verify(history, proof, budget=model.order + 1), "rejected certificate")
    if names is not None:
        require(set(proof.witnesses) <= names, "witness outside reference support")
    rejects_status = replace(proof, size=size + 1)
    require(
        not model.verify(history, rejects_status, budget=model.order + 1), "changed size accepted"
    )
    if history:
        require(not model.verify(history, proof, budget=len(history) - 1), "unaffordable report")
        require(
            not model.verify(history + history[:1], proof, budget=len(history) + 1),
            "repeated measurement",
        )


def replay(model, ref, view, side, name, word):
    trial = FeedbackEpisode(model, name, view=view)
    x = y = ref.all
    used = set()
    hist = ()
    while True:
        obs = trial.observe()
        h = model.order + 1 - len(hist)
        expected = measurements(ref.columns[side], (x, y)[side], used) if view == "counts" else ()
        require(
            set(vars(obs)) == {"order", "guarded", "view", "history", "counts", "arm",
                               "family", "informative"}
            and obs.family == "routing" and obs.informative == (),
            "unplanned disclosure",
        )
        require(
            (obs.order, obs.guarded, obs.view, obs.history, obs.remaining, obs.counts, obs.arm)
            == (
                ref.k,
                model.guarded,
                view,
                hist,
                h,
                expected,
                model.arm if view == "known" else None,
            ),
            "observed data",
        )
        require(
            obs.available == tuple(j for j in range(ref.width) if j not in used),
            "incorrect actions",
        )
        chosen = feedback_action(obs)
        optimal = ref.choose(view, side, x, y, h)
        require(chosen == optimal, "different decision or tie order", obs, chosen, optimal)
        if chosen is not None:
            answer = word >> chosen & 1
            hist += ((chosen, answer),)
            used.add(chosen)
            x, y = ref.follow(x, y, chosen, answer)
        result = trial.step(chosen)
        if chosen is not None and h > 1:
            require(result is None, "early resolution leaked")
            continue
        require(result is not None and trial.observe().history == hist, "missing final evidence")
        proof, score = result
        live = (x, y)[side]
        names = {v for i, v in enumerate(ref.data["left"]) if live >> i & 1}
        final_report(model, hist, proof, score, live.bit_count(), names)
        rejects(trial.step, None, error=RuntimeError)
        return score.reward, score.spent


def finite(k, guarded):
    ref = Exact(k, guarded)
    record = fixed(k, guarded)
    values = ref.values()
    require(values["counts"] == values["known"], "early arm benefit")
    require({"rows": ref.n, **values} == closed_values(k, guarded), "incorrect finite values")
    record["values"] = values
    record["conflicting_pairs"] = len(ref.conflicts)
    models = [ForecastInstrument(k, arm, guarded) for arm in ARMS]
    for side, model in enumerate(models):
        names = ref.data["left"]
        require(tuple(model.unrank(i) for i in range(model.n)) == names, "name order")
        require(tuple(model.word(name) for name in names) == ref.data[model.arm], "response")
        require({w for w in range(1 << ref.width) if model.contains(w)} == set(names), "membership")
        require(model.explicit().columns == tuple(ref.columns[side][: model.m]), "dense expansion")
        rejects(model.unrank, model.n)
    record["episodes"] = 0
    for view in VIEWS:
        actual = feedback_value(k, view, guarded=guarded)
        require([actual.solved, -actual.neg_cost] == values[view], "pooled value")
        totals = ref.replay(view)
        for side, device in enumerate(models[:2]):
            observed = [
                replay(device, ref, view, side, n, w)
                for n, w in zip(names, ref.data[device.arm], strict=True)
            ]
            require(
                [sum(col) for col in zip(*observed, strict=True)] == totals[side],
                "different run totals",
            )
            record["episodes"] += len(observed)
    ref.clear()
    return record
