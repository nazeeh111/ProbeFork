"""Post-design accounting of paired signed-to-priority switches.

Classify outcomes by equal *recorded transcripts* across the 16 simulated
truths and compare with the independent decision-tree replay. This grouping
works because evaluation is exhaustive and each policy is deterministic.
"""

from __future__ import annotations

import numpy as np

from .common import BASES, SEEDS, records, require
from .deployment import METHODS, METRICS, trial_tokens
from .population import words

CATEGORIES = (
    "open_invalid",
    "open_valid",
    "unique_invalid",
    "unique_valid",
    "tie_invalid",
    "tie_valid",
)


def classify(tokens, signatures):
    tape = tokens & 0xFFFFFFFF
    shared = tape[..., None] == tape[..., None, :]
    different = signatures[..., None] != signatures[..., None, :]
    unresolved = np.any(shared & different, axis=-1)
    unique = shared.sum(-1) == 1
    grades = tokens >> 52
    require(
        np.array_equal(grades == 2, (~unresolved) & (grades > 0)), "conclusive claim inconsistency"
    )
    return np.where(unresolved, 0, np.where(unique, 2, 4)) + (grades > 0)


def changes(m):
    """Rows are the first treatment and columns the second, with paired counts."""
    require(m.shape == (6, 6) and np.all(m >= 0), "transition counts")
    current = m.sum(0)
    previous = m.sum(1)
    net = current - previous
    new = m[:2, 2:].sum()
    lost = m[2:, :2].sum()
    gained = m[:2, 3::2].sum()
    forfeited = m[3::2, :2].sum()
    retained = m[2:, 3::2].sum() - m[3::2, 2:].sum()
    require(new - lost == net[2:].sum(), "availability decomposition")
    require(gained - forfeited + retained == net[3::2].sum(), "certificate decomposition")
    # The same true row can never move from a unique class to a tied class.
    require(m[2:4, 4:].sum() == m[4:, 2:4].sum() == 0, "ground-truth class changed")
    return dict(
        rows=m.tolist(),
        total=int(m.sum()),
        newly_conclusive=int(new),
        no_longer_conclusive=int(lost),
        certified_from_new=int(gained),
        certified_lost_with_evidence=int(forfeited),
        net_certificates_on_common_evidence=int(retained),
        net_conclusive=int(new - lost),
        net_certified=int(gained - forfeited + retained),
    )


def compare(folder, name, matrix):
    files = records(folder / "data" / f"{name}.jsonl.gz")
    design = np.asarray([[words(row["columns"][a]) for a in ("left", "right")] for row in files])
    total = np.zeros((len(BASES), 6, 6), np.int64)
    same_actions = np.zeros((6, 6), np.int64)
    horizons = np.zeros((2, 2, 6, 6), np.int64)
    for i, seed in enumerate(SEEDS):
        raw = trial_tokens(folder / "evaluation" / f"{name}-{seed}.npz", len(design), seed)
        status = classify(raw, design[None, :, :, None, :])
        for metric, part in (
            ("available", status >= 2),
            ("certified", (status == 3) | (status == 5)),
            ("valid", status % 2 == 1),
            ("ambiguous", status == 5),
        ):
            target = matrix[i, :, :, METRICS.index(metric)]
            require(np.array_equal(part.sum((2, 3, 4)).T, target), f"history grouping {metric}")
        u, v = [METHODS.index(f"{b}-evidence") for b in BASES]
        require(
            np.array_equal(raw[u] & 0xFFFFFFFF, raw[v] & 0xFFFFFFFF),
            "measurement-only policies differ",
        )
        same_actions += np.bincount((6 * status[u] + status[v]).ravel(), minlength=36).reshape(6, 6)
        for j, base in enumerate(BASES):
            old, new = [status[METHODS.index(f"{base}-{v}")] for v in ("signed", "priority")]
            total[j] += np.bincount((6 * old + new).ravel(), minlength=36).reshape(6, 6)
            paired = status[METHODS.index(f"{base}-paired")]
            for effect, (before, after) in enumerate(((old, new), (new, paired))):
                switching = 6 * before + after
                for h in (0, 1):
                    horizons[h, effect] += np.bincount(
                        switching[:, :, h].ravel(), minlength=36
                    ).reshape(6, 6)
    result = {k: changes(q) for k, q in zip(BASES, total, strict=True)}
    result["both"] = changes(total.sum(0))
    aligned = changes(same_actions)
    require(
        not aligned["newly_conclusive"] and not aligned["no_longer_conclusive"],
        "inconsistent readings",
    )
    require(np.array_equal(horizons[:, 0].sum(0), total.sum(0)), "budget split")
    by_horizon = {
        str(j + 3): dict(signed_to_priority=changes(arms[0]), priority_to_paired=changes(arms[1]))
        for j, arms in enumerate(horizons)
    }
    return dict(order=CATEGORIES, evidence_count_to_basis=aligned, by_horizon=by_horizon, **result)
