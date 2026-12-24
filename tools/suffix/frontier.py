"""What does a better certification count buy on the primary optical traces?

Keep every actual prefix. Rebuild the final decision on groups of explicit
response words. Report the gain in unique and ambiguous cases separately,
including the exact tradeoff as the credit for a tie varies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from probefork import Table
from tools.check_census import RESULTS, SEEDS

from .bounds import EVIDENCE, table
from .control import choose_final
from .model import ensure

FIELDS = (
    ["before_id", "before_tie", "after_id", "after_tie"]
    + [f"h{r}" for r in range(2, 17)]
    + ["keep_ids_id", "keep_ids_tie", "keep_all_id", "keep_all_tie", "gain_repeated"]
)


@lru_cache(maxsize=65536)
def guarded(t, live, incumbent):
    """Independently optimize over all actions subject to rowwise retention."""
    groups = t.blocks
    allowed = t.splitters(live)
    protected = sum(x for x in groups if x.bit_count() == 1)
    masks = {}
    for j in allowed:
        one = live & t.columns[j]
        masks[j] = sum(v for v in (one, one ^ live) if v in groups)
    result = []
    for kind, required in (
        ("none", 0),
        ("ids", masks[incumbent] & protected),
        ("all", masks[incumbent]),
    ):
        action = choose_final(t, live, incumbent=incumbent, preserve=kind)
        score = max(mask.bit_count() for mask in masks.values() if mask & required == required)
        ensure(masks[action] & required == required, "lost an old certificate")
        ensure(masks[action].bit_count() == score, "suboptimal guarded score")
        result.append(action)
    return tuple(result)


def score(words, traces, public=None):
    """Return before/after ID and tie counts and the hinge frequencies."""
    result = [0] * len(FIELDS)
    length = len(traces[0])
    ensure(1 <= len(words) == len(traces) <= 16, "wrong population")
    ensure(all(len(record) == length for record in traces), "unequal horizons")

    def certified(rows):
        if not rows or any(words[i] != words[rows[0]] for i in rows):
            return 0, 0
        return (1, 0) if len(rows) == 1 else (0, len(rows))

    def accumulate(first, best):
        # Keeping the original action exactly when it can succeed preserves
        # every former success. Restrict that condition to singleton successes
        # for the variant that preserves every old identification.
        ids = first if first[0] else best
        retain = first if sum(first) else best
        for j, amount in enumerate((*first, *best)):
            result[j] += amount
        for j, amount in enumerate((*ids, *retain), -5):
            result[j] += amount

    def visit(rows, time):
        chosen = traces[rows[0]][time]
        ensure(-1 <= chosen < 7, "invalid probe")
        ensure(all(traces[i][time] == chosen for i in rows), "hidden-dependent action")
        if chosen < 0:
            ensure(all(j == -1 for i in rows for j in traces[i][time:]), "action after stopping")
            credit = certified(rows)
            ensure(sum(credit) == len(rows), "early stop before resolution")
            accumulate(credit, credit)
            return

        def children(j):
            sides = [], []
            for i in rows:
                sides[(words[i] >> j) & 1].append(i)
            return sides

        if time < length - 1:
            parts = children(chosen)
            ensure(all(parts), "non-splitting prefix")
            for part in parts:
                visit(part, time + 1)
            return

        values = {}
        for j in range(7):
            left, right = children(j)
            if not left or not right:
                continue
            i, t = certified(left)
            k, u = certified(right)
            values[j] = i + k, t + u
        ensure(chosen in values, "invalid final purchase")
        first = values[chosen]
        best = max(values.values(), key=sum)
        ensure(
            all(x == best or sum(x) < sum(best) for x in values.values()),
            "equal total with different ID and tie counts",
        )
        accumulate(first, best)
        if public is not None:
            choices = guarded(public, sum(1 << i for i in rows), chosen)
            predicted = best, first if first[0] else best, first if sum(first) else best
            ensure(tuple(values[j] for j in choices) == predicted, "portable rule mismatch")
        if (1, 0) in values.values() and best[1]:
            ensure(best[0] == 0, "only a genuine tradeoff defines a hinge")
            result[2 + best[1]] += 1
        if sum(first) < sum(best) and len({words[i] for i in rows}) < len(rows):
            result[-1] += sum(best) - sum(first)

    visit(list(range(len(words))), 0)
    return result


def population(results=RESULTS, portable=False):
    inventory = json.loads((results / "audit/provenance/ledger.json").read_text())["archives"]
    total = np.zeros((len(SEEDS), 320, len(FIELDS)), np.int64)
    names = None
    for budget in (3, 4):
        for arm in ("left", "right"):
            file = results / "paths" / f"optics-{budget}-{arm}.npz"
            ensure(
                hashlib.sha256(file.read_bytes()).hexdigest() == inventory[file.name]["sha256"],
                "unverified traces",
            )
            with np.load(file, allow_pickle=False) as data:
                order = data["ids"].tolist()
                if names is not None:
                    ensure(order == names, "apparatus order")
                names = order
                labels = data["names"].tolist()
                cols = data["columns"].tolist()
                take = [labels.index(f"smol:{s}") for s in SEEDS]
                paths = data["traces"][take].tolist()
            for i, tests in enumerate(cols):
                words = [sum(((c >> r) & 1) << j for j, c in enumerate(tests)) for r in range(16)]
                public = Table(16, tests) if portable else None
                for k, records in enumerate(paths):
                    total[k, i] += score(words, records[i], public)
    ensure(len(set(names)) == 320, "incomplete apparatus list")
    guarded.cache_clear()
    return names, total


def interval(data):
    """Resample whole seeds and whole systems independently, preserving both arms."""
    m, n, p = data.shape
    rng = np.random.default_rng(81281)
    sample_seed = rng.integers(m, size=(10000, m))
    sample_system = rng.integers(n, size=(10000, n))
    estimate = np.empty((10000, p))
    for i in range(0, 10000, 100):
        draw = data[sample_seed[i : i + 100, :, None], sample_system[i : i + 100, None, :]]
        estimate[i : i + 100] = draw.mean(axis=(1, 2)) * 100 / 64
    return np.quantile(estimate, [0.025, 0.975], axis=0).T


def summarize(folder, write=False, portable=False):
    names, data = population(portable=portable)
    totals = data.sum(axis=(0, 1))
    before_i, before_t, after_i, after_t = map(int, totals[:4])
    hinges = {str(i): int(totals[i + 2]) for i in range(2, 17) if totals[i + 2]}
    deltas = data[:, :, 2:4] - data[:, :, :2]
    differences = np.concatenate((deltas, deltas.sum(axis=2, keepdims=True)), axis=2)
    keep = {}
    for tag, fields in (("keep_ids", (-5, -4)), ("keep_all", (-3, -2))):
        protected = data[:, :, fields]
        delta = protected - data[:, :, :2]
        ensure((delta >= 0).all(), "lost a formerly certified outcome count")
        ensemble = np.concatenate((delta, delta.sum(axis=2, keepdims=True)), axis=2)
        keep[tag] = {
            "after": protected.sum(axis=(0, 1)).tolist(),
            "before_to_after_pp": (ensemble.mean(axis=(0, 1)) * 100 / 64).tolist(),
            "descriptive_95_pp": interval(ensemble).tolist(),
            "positive_seeds": (ensemble.sum(axis=1) > 0).sum(axis=0).tolist(),
        }
    bands = interval(differences)
    report = {
        **keep,
        "trials": int(len(SEEDS) * len(names) * 64),
        "before": [before_i, before_t],
        "after": [after_i, after_t],
        "before_to_after_pp": (differences.mean(axis=(0, 1)) * 100 / 64).tolist(),
        "descriptive_95_pp": bands.tolist(),
        "positive_seeds": (differences.sum(axis=1) > 0).sum(axis=0).tolist(),
        "gain_on_repeated_states": int(totals[-1]),
        "tradeoffs": hinges,
        "id_first": [
            after_i + sum(hinges.values()),
            after_t - sum(int(i) * v for i, v in hinges.items()),
        ],
    }
    with (folder / "traces.csv").open(encoding="utf8") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["cohort"] == "optics" and r["policy"] == "smol"
        ]
    for i, seed in enumerate(SEEDS):
        blocks = [r for r in rows if r["seed"] == str(seed)]
        ensure(len(blocks) == 4, "missing arm or budget")
        calc = data[i].sum(axis=0)
        for key, expected in (
            ("certified", calc[0] + calc[1]),
            ("repaired", calc[2] + calc[3]),
            ("repeated_lost_rows", calc[-1]),
        ):
            ensure(sum(int(r[key]) for r in blocks) == expected, "prefix replay discrepancy")
    records = [
        {"seed": seed, "system": system, **dict(zip(FIELDS, data[i, j].tolist(), strict=True))}
        for i, seed in enumerate(SEEDS)
        for j, system in enumerate(names)
    ]
    table(records, folder / "frontier.csv.gz", write)
    target = folder / "frontier.json"
    if write:
        with target.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    else:
        ensure(json.loads(target.read_text()) == report, "changed repair analysis")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path)
    p.add_argument("--check-policy", action="store_true", help="verify rowwise retention bounds")
    args = p.parse_args()
    result = summarize(args.write or EVIDENCE, bool(args.write), args.check_policy)
    print(json.dumps(result, indent=2))
