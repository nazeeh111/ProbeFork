"""Execute the released joint policy on the trusted simulator using the standard library.

Run from the checkout with python -m tools.joint.demo --help.
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from probefork import Episode, Family, Panel, Report

from .portable import DEPLOYMENTS, JointPolicy

SOURCE = Path(__file__).resolve().parent
RELEASE = SOURCE / "evidence"
POPULATION = SOURCE.parents[1] / "results/datasets"


def apparatus(cohort, index):
    if index < 0:
        raise ValueError("negative apparatus index")
    with gzip.open(POPULATION / f"{cohort}.jsonl.gz", "rt", encoding="utf-8") as f:
        for j, line in enumerate(f):
            if j == index:
                x = json.loads(line)
                if x["id"] != f"{cohort}-{index:05d}":
                    raise ValueError("different apparatus in archive")
                return Family.from_dict(x["family"])
    raise ValueError("apparatus index outside the published dataset")


def play(policy: JointPolicy, panel: Panel, truth: int, budget: int) -> dict:
    """The driver knows the fault. Only a public Observation reaches the policy."""
    env = Episode(panel, truth, budget)
    state = env.observe()
    while state.remaining:
        state = env.measure(policy(state))
    claim = policy(state)
    if type(claim) is not Report:
        raise TypeError("policy submitted no report")
    result = env.submit(claim)
    # Derive diagnostics only after the agent's final submission.
    t = state.table
    split = [
        j in t.splitters(t.survivors(state.history[:i]))
        for i, (j, _) in enumerate(state.history)
    ]
    return dict(
        history=state.history,
        proposal=asdict(claim),
        result=asdict(result),
        informative=split,
        sufficient=not t.splitters(state.live),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RELEASE)
    parser.add_argument(
        "--cohort", choices=("optics", "circuit", "wide", "rewire"), default="optics"
    )
    parser.add_argument(
        "--system", type=int, default=0, help="zero-based apparatus index"
    )
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--truth", type=int, default=0, help="zero-based hidden row")
    parser.add_argument("--budget", type=int, default=3, choices=(3, 4))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument(
        "--mode",
        choices=tuple(DEPLOYMENTS),
        default="count",
    )
    args = parser.parse_args()
    player = JointPolicy.released(args.seed, args.mode, folder=args.folder)
    panel = getattr(apparatus(args.cohort, args.system), args.arm)
    print(json.dumps(play(player, panel, args.truth, args.budget), indent=2))


if __name__ == "__main__":
    main()
