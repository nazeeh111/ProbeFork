"""Run a deterministic sample and the counterexamples through the Episode interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from probefork import Panel

from .demo import apparatus, play
from .portable import JointPolicy
from .sensitivity import EXTRAS
from .study import (
    ARMS,
    BUDGETS,
    DEPLOY,
    EVALUATE,
    SEEDS,
    arrays,
    emit,
    json_text,
    require,
)


def verify_actual(demo, raw, key):
    history = [j + 128 * x for j, x in demo["history"]]
    report = demo["proposal"]
    grading = demo["result"]
    verdict = report["verdict"]
    code = {"identified": 0, "ambiguous": 1}.get(verdict)
    if code is None:
        code = 2 + report["separator"]
    mask = sum(1 << i for i in report["candidates"])
    require(
        history + [255] * (4 - len(history)) == raw["purchase"][key].tolist()
        and mask == raw["masks"][key]
        and code == raw["claims"][key]
        and grading["reward"] == raw["reward"][key]
        and grading["spent"] == len(history)
        and grading["valid"] == (grading["reward"] >= 0)
        and grading["unjustified"] == (code < 2 and not grading["valid"]),
        "simulator recording disagrees with deployment archive",
    )


def challenge(root):
    policy = JointPolicy(json.loads((root / "deploy/101.json").read_text())["count"])
    traces = {}
    for source in ("penalties", "examples"):
        archive = json.loads((root / "conflict" / f"{source}.json").read_text())
        for name, case in archive.items():
            panel = Panel.from_dict(case["panel"])
            trials = [
                play(policy, panel, i, case["budget"]) for i in range(panel.compile().n)
            ]
            rewards = [q["result"]["reward"] for q in trials]
            total = sum(rewards)
            solved = rewards.count(1)
            exposed = sum(x["sufficient"] for x in trials)
            all_split = all(all(x["informative"]) for x in trials)
            if source == "penalties":
                require(
                    total == case["deployed_reward"]
                    and solved == case["deployed_positive"]
                    and [exposed, solved, rewards.count(-1)] in case["outputs"],
                    "unknown counterexample behavior",
                )
                if name.startswith("informative"):
                    require(all_split, "uninformative action in counterexample")
            traces[name] = dict(
                outcomes=trials,
                positives=solved,
                total_reward=total,
                exposed=exposed,
                all_splitting=all_split,
            )
            print(
                name,
                "reward",
                total,
                "exposed",
                exposed,
                "solved",
                solved,
                "all_split",
                all_split,
            )
    emit(root / "conflict/realized.json", json_text(traces))


def check(root, *, seeds=SEEDS):
    # Preserve the original checks and replay the two subsequent sets of
    # checkpoints on the same systems, truths and budgets where available.
    for directory, methods, systems in (
        (root, DEPLOY, EVALUATE),
        (root / "basis", ("basis",), EVALUATE),
        (root / "sensitivity", EXTRAS, ("optics",)),
    ):
        verify_group(root, directory, methods, systems, seeds)


def verify_group(root, directory, methods, systems, seeds):
    # One fixed system per cohort, one truth per seed. Both arms and budgets.
    episodes = 0
    for name in systems:
        family = apparatus(name, 0)
        family.check()
        for j, seed in enumerate(seeds):
            raw = arrays(directory / "evaluation" / f"{name}-{seed}.npz")
            require(tuple(raw["names"]) == methods and raw["seed"] == seed, "wrong cohort")
            for m, method in enumerate(methods):
                actor = JointPolicy.released(seed, method, folder=root)
                for a, arm in enumerate(ARMS):
                    for b, budget in enumerate(BUDGETS):
                        outcome = play(actor, getattr(family, arm), j, budget)
                        verify_actual(outcome, raw, (m, 0, a, b, j))
                        episodes += 1
        print(name, "checked through real device simulators", flush=True)
    emit(
        directory / "episodes.json",
        json_text(
            dict(
                systems=systems,
                index=0,
                seeds=seeds,
                policies=methods,
                hidden_rows=list(range(len(seeds))),
                episodes=episodes,
            )
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--examples", action="store_true", help="adversarial circuits only"
    )
    args = parser.parse_args()
    challenge(args.folder)
    if not args.examples:
        check(args.folder)
