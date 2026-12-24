"""A pivotal history, information boundaries and command-line replay."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

from probefork import (
    FeedbackEpisode,
    FeedbackOracle,
    ForecastInstrument,
    ImplicitReport,
    Result,
    feedback_action,
)
from probefork.__main__ import main

from . import VIEWS, rejects, require
from .tree import Exact
from .verify import final_report


def reveal():
    # Both true names have context 3, x=y=z=w=0 and return zero on e.
    a, b = [ForecastInstrument(3, arm) for arm in ("left", "right")]
    pair = [FeedbackEpisode(a, 3, view="counts"), FeedbackEpisode(b, 3 + (1 << a.e), view="counts")]
    for j in (0, 1, a.e):
        require(pair[0].observe() == pair[1].observe(), "premature distinction")
        require(all(game.step(j) is None for game in pair), "early stop")
    left, right = [game.observe() for game in pair]
    require(left.history == right.history == ((0, 1), (1, 1), (a.e, 0)), "observations differ")
    require(left.counts == ((2, 1, 1), (3, 2, 0), (4, 2, 0), (5, 2, 0)), "left offers")
    require(right.counts == ((2, 2, 0), (3, 1, 1), (4, 2, 0), (5, 2, 0)), "right offers")
    require((feedback_action(left), feedback_action(right)) == (2, 3), "wrong splitters")
    rejects(feedback_action, replace(left, counts=()))
    rejects(feedback_action, replace(left, arm="left"))
    oracle = FeedbackOracle(a.explicit(), b.explicit())
    rejects(oracle.choose, 1, left.history, view="counts")
    require(
        oracle.choose(1, left.history, view="counts", arms=(True, False)) == 2, "lost disclosure"
    )
    require(oracle.choose(1, left.history, view="raw") == 2, "raw tie order")
    for game, action in zip(pair, (2, 3), strict=True):
        proof, score = game.step(action)
        require(proof.verdict == "identified" and score.reward == 1, "revealed decision")
        rejects(game.step, None, error=RuntimeError)
    # A raw singleton must not receive a pre-decision signal from the final reader.
    raw = FeedbackEpisode(a, 7, view="raw")
    for j in (0, 1, 2):
        require(raw.step(j) is None, "premature raw signal")
    obs = raw.observe()
    require(a.count(obs.history) == 1 and obs.arm is None and not obs.counts, "raw observation")
    rejects(raw.step, 2)
    require(raw.step(None)[1].reward == 1, "raw submission")
    return {"history": [list(x) for x in left.history], "last_tests": [2, 3]}


def command(*args, fail=False):
    out, err = StringIO(), StringIO()
    with (
        patch.object(sys, "argv", ["probefork", "feedback", *map(str, args)]),
        redirect_stdout(out),
        redirect_stderr(err),
    ):
        try:
            main()
        except SystemExit as exc:
            require(
                fail and exc.code == 2 and err.getvalue(), "unexpected CLI failure", err.getvalue()
            )
            return None
    require(not fail and not err.getvalue(), "expected CLI rejection")
    return json.loads(out.getvalue())


def run():
    for guarded in (False, True):
        ref = Exact(4, guarded)
        for side, arm in enumerate(("left", "right")):
            model = ForecastInstrument(4, arm, guarded)
            name = ref.data["left"][-1 if guarded else 1]
            args = ["--order", 4, "--arm", arm, "--name", name]
            if not guarded:
                args.append("--core")
            result = command(*args)
            physical = command(*args, "--grating")
            require(
                result == {**physical, "mode": "symbolic"} and physical["mode"] == "grating",
                "optical replay",
            )
            require(
                result["candidates"] == ref.n and result["denominator"] == 2 * ref.n,
                "command-line population",
            )
            word = ref.data[arm][ref.data["left"].index(name)]
            for view in VIEWS:
                report = result[view]
                require(
                    [report["optimal_count"], report["policy_purchases"]] == ref.values()[view],
                    "CLI totals",
                )
                x = y = ref.all
                h = 5
                hist = tuple(map(tuple, report["history"]))
                for j, answer in hist:
                    require(
                        j == ref.choose(view, side, x, y, h) and answer == word >> j & 1,
                        "CLI decision",
                    )
                    x, y = ref.follow(x, y, j, answer)
                    h -= 1
                require(h == 0 or ref.choose(view, side, x, y, h) is None, "premature CLI stop")
                payload = report["report"]
                proof = ImplicitReport(**{**payload, "witnesses": tuple(payload["witnesses"])})
                final_report(
                    model, hist, proof, Result(**report["result"]), (x, y)[side].bit_count(), None
                )
        ref.clear()
    command("--order", 2, fail=True)
    command("--order", 4, "--name", -1, fail=True)
    command("--seed", 1, "--name", 0, fail=True)
    return {"contrast": reveal(), "symbolic_and_physical_pairs": 4, "rejections": 3}
