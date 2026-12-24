"""Experiment with two one-bit detectors that agree on every declared row."""

from __future__ import annotations

import argparse
import json
from random import Random

from probefork import indices

from .pair import DetectorPair

CLAIMS = ("nominal", "rival", "tie", "open")


def verdict(table, history):
    """The goal is to identify the implementation, irrespective of exact fault."""
    live = table.survivors(history)
    marker = 1 << (table.n - 1)
    if not live & marker:
        return "nominal"
    if live == marker:
        return "rival"
    return "open" if table.splitters(live) else "tie"


def summary(pair):
    return dict(
        case=pair.identifier,
        declared_rows=pair.declared.n,
        expanded_rows=pair.single.n,
        rival=pair.names[-1][0],
        single_pin_collisions={i: pair.names[i] for i in pair.collisions()},
        guaranteed_purchases=dict(
            pin=pair.planner().minimum_depth(),
            comparator=pair.planner(nonlinear=True).minimum_depth(),
        ),
    )


def play(pair, *, nonlinear, budget, seed, ask=input, emit=print):
    table = pair.nonlinear if nonlinear else pair.single
    rng = Random(seed)
    rival = table.n - 1
    others = pair.collisions() or tuple(range(rival))
    row = rival if rng.randrange(2) else rng.choice(others)
    emit(f"{pair.identifier}   |   {budget} purchases   |   {table.n} possible functions")
    emit("Is the device the nominal design, possibly faulty, or its healthy rival?")
    emit("All named faults count as alternatives when checking your report.")
    for j, test in enumerate((*pair.tests, pair.sensors[int(nonlinear)])):
        emit(f"  {j}  {test}")
    emit("Buy a test by number. Finish with nominal, rival, tie or open.")
    emit("A tie requires agreement on every installed test. Open earns no credit.")
    history = ()
    while True:
        live = table.survivors(history)
        emit(f"{live.bit_count()} candidates remain. Purchases left {budget - len(history)}.")
        choice = ask("> ").strip().lower()
        if choice in CLAIMS:
            break
        if choice not in tuple(map(str, range(table.m))):
            emit("Enter a listed test or a report.")
            continue
        j = int(choice)
        if len(history) == budget or any(j == k for k, v in history):
            emit("Test already used or budget exhausted. You can finish with a report.")
            continue
        bit = table.read(row, j)
        emit(f"Test {j} returned {bit}.")
        history += ((j, bit),)
    result = verdict(table, history)
    score = int(result == choice and result != "open")
    emit(f"Supported verdict {result}. Score {score}.")
    if result == "open":
        emit(f"Test {table.splitters(live)[0]} still separates candidates.")
    elif result == "tie":
        emit("Every survivor has the same complete response word.")
        for i in indices(live):
            emit(f"  {i}  {', '.join(pair.names[i])}")
    emit(f"Actual response class {row}  {', '.join(pair.names[row])}")
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", default="add8u_0FP-pins-002")
    p.add_argument("--role", choices=("ordinary", "left", "right"))
    p.add_argument("--play", action="store_true", help="buy measurements interactively")
    p.add_argument("--detector", choices=("pin", "comparator"), default="pin")
    p.add_argument("--budget", type=int, choices=range(1, 9), default=3)
    p.add_argument("--seed", type=int, help="repeat a held-out truth")
    args = p.parse_args()
    try:
        pair = DetectorPair.archived(args.id, role=args.role)
        if args.play:
            play(pair, nonlinear=args.detector == "comparator", budget=args.budget, seed=args.seed)
        else:
            print(json.dumps(summary(pair), indent=2))
    except EOFError:
        p.exit(1, "No report submitted.\n")
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
