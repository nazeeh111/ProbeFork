"""Exercise the CLI, grating simulator and optical export on independently ranked names."""

from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from probefork import ImplicitEpisode, ImplicitReport, Mixture
from probefork.__main__ import main
from tools.implicitcheck.optics import readings

from . import ARMS, RULES, check, table
from .policy import Direct, display
from .ranks import Cylinder


def optics():
    summary = Counter()
    for rule in RULES:
        for t, b in ((2, 1), (32, 16)):
            for q in (b - 1, b, b + 1):
                z = (1 << q) - 1
                reference = Cylinder(t, b, rule, "left")
                rows = reference.data[q - b + 1, q & 1]
                # A common singleton and the crossing site at 0.
                for site in (0, 7):
                    _, bit, _ = next(row for row in rows if row[0] == site)
                    name = site | (z << 5) | (bit << reference.e)
                    geometry = None
                    for arm in ARMS:
                        model = Mixture(t + 2, arm, b, rule == "union")
                        _, word = Cylinder(t, b, rule, arm).rank_word(name)
                        panel = model.specimen(name).as_dict()
                        physical = panel["apparatus"], panel["hypotheses"]
                        if geometry is None:
                            geometry = physical
                        check(geometry == physical, "arm changed aperture")
                        bits = tuple(word >> j & 1 for j in range(model.m))
                        check(readings(panel) == bits, "independent detector calculation")
                        summary["detectors"] += model.m
                        if t == 2 or q == b:
                            game = ImplicitEpisode(model, name, model.m, grating=True)
                            for j in reversed(range(model.m)):
                                obs = game.measure(j)
                                check(obs.history[-1] == (j, bits[j]), "physical reading")
                            result = game.submit(model.prove(obs.history))
                            check(result.reward == 1 and result.spent == model.m, "optical result")
                            summary["full_episodes"] += 1
                    summary["apertures"] += 1
    return dict(summary)


def call(*args, fail=False):
    output, errors = StringIO(), StringIO()
    argv = ["probefork", "mixture", *map(str, args)]
    with patch.object(sys, "argv", argv), redirect_stdout(output), redirect_stderr(errors):
        try:
            main()
        except SystemExit as exc:
            check(
                fail and exc.code == 2 and errors.getvalue(),
                "unexpected CLI failure",
                errors.getvalue(),
            )
            return None
    check(not fail and not errors.getvalue(), "expected CLI error")
    return json.loads(output.getvalue())


def replay(record):
    t, arm, b = record["order"] - 2, record["arm"], record["threshold"]
    rule = "union" if record["compact"] else "distance"
    ref = Cylinder(t, b, rule, arm)
    _, word = ref.rank_word(record["replay_name"])
    hist = tuple(map(tuple, record["history"]))
    check(len(dict(hist)) == len(hist) <= record["budget"], "CLI history")
    check(all(0 <= j < ref.m and word >> j & 1 == x for j, x in hist), "CLI response")
    report = dict(record["report"])
    report["witnesses"] = tuple(report["witnesses"])
    ref.report(hist, ImplicitReport(**report))
    solved = int(report["verdict"] != "unresolved")
    check(
        record["result"]
        == {"reward": solved, "valid": True, "spent": len(hist), "unjustified": False},
        "CLI verdict",
    )
    return tuple(word >> j & 1 for j in range(ref.m))


def cli():
    temp = Path("work/mixturecheck")
    temp.mkdir(parents=True, exist_ok=True)
    export = temp / f"panel-{uuid4().hex}.json"
    args = (
        "--order",
        5,
        "--threshold",
        3,
        "--arm",
        "right",
        "--compact",
        "--policy",
        "optimal",
        "--name",
        7,
    )
    symbolic = call(*args)
    optical = call(*args, "--grating", "--specimen", export)
    expected = replay(symbolic)
    check(replay(optical) == expected, "optical replay")
    check(
        symbolic == {**optical, "mode": "symbolic"} and optical["mode"] == "grating",
        "CLI modes differ",
    )
    raw = export.read_bytes()
    check(readings(json.loads(raw)) == expected, "CLI panel")
    call(*args, "--specimen", export, fail=True)
    check(export.read_bytes() == raw, "overwrote specimen")
    reference = Direct(table(3, 3, "union")["right"], 9)
    optimum = display(reference.best(reference.full, 6))
    check([symbolic["optimal_count"], symbolic["total_purchases"]] == optimum, "CLI optimum")
    check(
        symbolic["root_counts"]
        == {str(j): v[0] for j, v in reference.q(reference.full, 6, 0).items()},
        "CLI forced values",
    )
    for arm in ARMS:
        replay(call("--order", 4, "--arm", arm, "--policy", "entropy", "--budget", 1))
        record = call("--order", 34, "--arm", arm, "--seed", 77)
        replay(record)
        check(
            record["optimal_count"]
            == {"left": 17664611434, "right": 16544781356, "base": 33361018372}[arm],
            "large prefix count",
        )
    for invalid in (
        ("--name", 1),
        ("--order", 2),
        ("--threshold", -1),
        ("--seed", 1, "--name", 7),
        ("--budget", -1),
    ):
        call(*invalid, fail=True)
    return {"replays": 8, "invalid": 6, "small_optimum": optimum}
