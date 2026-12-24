"""Run the public command from the checkout and replay its JSON evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import mkdtemp

from probefork.implicit import Implicit, ImplicitReport

from . import ARMS, ROOT, bounds, check, report_fields
from .large import Reference
from .optics import readings


def run(*args, failure=False):
    process = subprocess.run(
        [sys.executable, "-BS", "-m", "probefork", "implicit", *map(str, args)],
        capture_output=True,
        cwd=ROOT,
        text=True,
        check=False,
    )
    if failure:
        check(
            process.returncode == 2 and process.stderr and not process.stdout, "invalid CLI status"
        )
        return
    check(process.returncode == 0, f"CLI failed: {process.stderr}")
    return json.loads(process.stdout)


def replay(entry, *, seed=None):
    k, arm, name = (entry["upgrade_bounds"]["order"], entry["arm"], entry["replay_name"])
    ref = Reference(k)
    prediction = ref.word(name, arm)
    actual = tuple(tuple(line) for line in entry["history"])
    model = Implicit(k, arm)
    budget = model.m if arm == "base" else k + 1
    check(
        entry["upgrade_bounds"] == bounds(k)
        and entry["budget"] == budget
        and len(actual) <= budget
        and len(dict(actual)) == len(actual)
        and all(0 <= j < model.m and value == (prediction >> j) & 1 for j, value in actual),
        "CLI history is not feasible for the named row",
    )
    if seed is not None:
        check(ref.rank(arm, (), name) == Random(seed).randrange(bounds(k)["rows"]), "wrong seed")
    if arm == "base":
        check(tuple(j for j, _ in actual) == tuple(range(model.m)), "incomplete base scan")
    else:
        check(actual[0][0] == (k + 3 if arm == "left" else 3), "wrong CLI policy opening")
    size = ref.count(arm, actual)
    raw = entry["report"]
    report = ImplicitReport(**(raw | {"witnesses": tuple(raw["witnesses"])}))
    report_fields(report, actual, size, lambda x: ref.word(x, arm))
    check(size == report.size and model.verify(actual, report, budget=budget), "invalid CLI report")
    reward = int(size == 1 or arm == "base")
    check(
        entry["result"]
        == {
            "spent": len(actual),
            "reward": reward,
            "valid": True,
            "unjustified": False,
        },
        "wrong CLI reward or purchases",
    )
    ref.clear()
    return report.verdict


def cli():
    directory = ROOT / "work/implicit-review"
    directory.mkdir(parents=True, exist_ok=True)
    # Retain this probe of the exclusive-write contract in the ignored work directory.
    sample = Path(mkdtemp(prefix="export-", dir=directory)) / "mask.json"
    verdicts = {}
    for arm in ARMS:
        args = ("--order", 18, "--name", 65, "--arm", arm)
        symbolic = run(*args)
        extra = ("--specimen", sample) if arm == "left" else ()
        physical = run(*args, "--grating", *extra)
        check(
            physical == (symbolic | {"mode": "grating"}) and symbolic["mode"] == "symbolic",
            "physical and symbolic CLI runs differ",
        )
        verdicts[arm] = replay(physical)
        if arm == "left":
            original = sample.read_bytes()
            data = json.loads(original)
            check(
                readings(data) == tuple((65 >> j) & 1 for j in range(22)),
                "CLI disk specimen reads incorrectly",
            )
            run("--order", 18, "--name", 2, "--specimen", sample, failure=True)
            check(sample.read_bytes() == original, "CLI overwrote the specimen")
    check(
        verdicts == {"left": "identified", "right": "identified", "base": "ambiguous"},
        "fixture verdicts",
    )
    seeded = run("--order", 40, "--arm", "right", "--seed", 991)
    replay(seeded, seed=991)
    clone = run("--order", 40, "--arm", "right", "--name", seeded["replay_name"])
    check(clone == seeded, "could not replay a seeded row by name")
    run("--name", 0, failure=True)
    run("--order", 2, failure=True)
    run("--name", 65, "--seed", 3, failure=True)
    return {
        "optical_exports": 1,
        "specimen_sha256": sha256(sample.read_bytes()).hexdigest(),
        "paired_runs": len(verdicts),
        "verdicts": verdicts,
        "seeded_order_40": seeded["replay_name"],
        "overwrite_rejected": True,
    }
