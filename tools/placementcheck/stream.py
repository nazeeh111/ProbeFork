"""Replay all bank trials, including rejected candidates and collisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DEFAULT, counter, digest, earlier, register, report, rows, source, specifications
from .forest import require
from .sampler import replay


def draw(name, spec, devices, signatures, progress=None):
    accepted, ledger, collisions = [], [], []
    for seed in range(spec["start"], spec["start"] + 1_000_000):
        gaps, raw = replay(seed, spec)
        tag = None
        if raw is not None:
            if register(raw, devices, signatures):
                tag = f"{name}-{len(accepted):05d}"
                accepted.append(dict(raw, id=tag, seed=seed))
            else:
                tag = "collision"
                collisions.append([seed, digest(raw)])
        ledger.append([seed, gaps, tag])
        if len(accepted) == spec["count"]:
            break
        if progress and len(ledger) % 1000 == 0:
            progress(name, len(ledger), len(accepted))
    require(len(accepted) == spec["count"], "exhausted", name)
    return accepted, ledger, collisions


def check(root, name, result):
    data, ledger, collisions = result
    saved, trail, description = rows(root, name)
    require(
        digest(saved) == digest(data) and digest(trail) == digest(ledger),
        "bank replay disagreement",
        name,
    )
    require(
        [r[0] for r in collisions] == [t[0] for t in trail if t[2] == "collision"],
        "wrong exclusions",
        name,
    )
    return dict(
        **description,
        collision_rows=digest(collisions),
        feasible_gaps=counter(g for _, sequence, _ in ledger for g in sequence),
        candidates_per_seed=counter(len(sequence) for _, sequence, _ in ledger),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    source(args.root)
    systems, signatures = earlier(args.root)
    results = {}
    for name, spec in specifications().items():
        trials = draw(name, spec, systems, signatures)
        results[name] = check(args.root, name, trials)
    report(results, "stream.json", args.print)
    if not args.print:
        print(f"Matched all {sum(v['banks'] for v in results.values()):,} bank trials.")


if __name__ == "__main__":
    main()
