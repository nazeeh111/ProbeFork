"""Centralized achievable intersections for every matched menu pair."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from experiments.merge import write_npz, load
from probefork import JointOracle, Table
from .data import load as panels, plan, require, SPEC


def certificate(oracle, b, priority):
    """Check that both locally executable trees attain the advertised sets."""
    v = oracle.value(b, first=priority)
    policies = oracle.policies(b, first=priority)
    out = np.full((2, 16, b), -1, np.int8)
    for j, (solver, policy, expected) in enumerate(
        zip((oracle.left, oracle.right), policies, (v.left, v.right), strict=True)
    ):
        t = solver.table

        def follow(s, h, t=t, policy=policy, j=j):
            action = policy.choose(s, h)
            if action is None:
                return 0 if t.splitters(s) else s
            a = s & t.columns[action]
            require(h > 0 and 0 < a < s, "illegal witness")
            for i in range(16):
                if s >> i & 1:
                    out[j, i, b - h] = action
            return follow(a, h - 1) | follow(s ^ a, h - 1)

        require(follow(t.full, b) == expected, "policy missed advertised set")
    return (v.left, v.right), out


def calculate(columns, b):
    arms = JointOracle(*(Table(16, tuple(map(int, cols))) for cols in columns))
    n1, n2 = (len(x.frontier(b)) for x in (arms.left, arms.right))
    masks = []
    decisions = []
    for p in ("both", "total"):
        x, paths = certificate(arms, b, p)
        masks.append(x)
        decisions.append(paths)
    return (n1, n2), masks, decisions


def run(folder, *, check=False):
    plan()
    for cohort in SPEC:
        n, pop = panels(folder, cohort)
        require(n == 16, "wrong support")
        for b in (3, 4):
            path = folder / "reference" / f"{cohort}-{b}.npz"
            records = []
            for i, c in enumerate(pop):
                records.append(calculate(c, b))
                if (i + 1) % 80 == 0:
                    print(cohort, b, i + 1, "checked", flush=True)
            counts, masks, paths = zip(*records, strict=True)
            if check:
                require(path.is_file(), "missing joint reference")
            write_npz(
                path,
                columns=pop,
                frontier=np.array(counts, np.int32),
                wins=np.array(masks, np.uint32),
                traces=np.array(paths, np.int8),
            )
            winners = load(path)["wins"]
            joint = np.bitwise_count(winners[:, :, 0] & winners[:, :, 1]).astype(int)
            total = np.bitwise_count(winners).sum(2)
            require(
                np.all(joint[:, 0] >= joint[:, 1]) and np.all(total[:, 0] <= total[:, 1]),
                "dominance",
            )
            print(
                cohort,
                b,
                "joint counts",
                joint.sum(0),
                "strict",
                np.sum(joint[:, 0] > joint[:, 1]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, check=args.check)
