"""Integer contrasts and independent checks against both new and earlier reports."""

import csv
import gzip
from fractions import Fraction
from functools import cache

import numpy as np

from .inventory import RESULTS, ROOT, study_arms
from .projections import require

CONTROLS = ("smol_init", "smol_standard", "smol_ordinary", "entropy", "rollout")
STAGES = ("first", "middle", "last", "total")
PREVIOUS = RESULTS / "tables"
SUFFIX = ROOT / "tools" / "suffix" / "evidence"


def indexed(path, keys):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf8") as stream:
        data = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in keys.split())
            require(key not in data, f"duplicate {path.name} row {key}")
            data[key] = row
    return data


def close(x, y, why, tol=2e-13):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(a.shape == b.shape and np.all(np.abs(a - b) <= tol), f"{why}: {x} differs from {y}")


def fields(row, keys):
    return [float(row[k]) for k in keys.split()]


def stages(h):
    """Work in signed integer counts until averaging over all design factors."""
    loss = -np.diff(h.astype(np.int32), axis=-1)
    x = np.stack(
        (
            loss[:, :, 0],
            loss[:, :, 1:-1].sum(-1, dtype=np.int32),
            loss[:, :, -1],
            h[:, :, -1],
            h[:, :, 0],
        ),
        axis=-1,
    )
    require(np.all(x >= 0) and np.all(x[:, :, :4].sum(-1) == x[:, :, 4]), "stage identity")
    return x


def panels(spec, h):
    """Return signed integer totals per system and the corresponding row denominator."""
    values = {}
    for (cohort, arm, b), arr in h.items():
        values[cohort, str(b), arm] = (stages(arr), spec[cohort]["n"])
    for cohort, cfg in spec.items():
        arms = study_arms(cfg)
        for label, budgets in (("3", [3]), ("4", [4]), ("avg", [3, 4])):
            raw = [values[cohort, str(b), a][0] for a in arms for b in budgets]
            values[cohort, label, "study"] = (
                np.add.reduce(raw, dtype=np.int32),
                cfg["n"] * len(raw),
            )
    return values


def check_policy_rows(target, names, values):
    """Check every replicate and method, including earlier nonstudy panels."""
    seed_rows = indexed(PREVIOUS / "seedwise.csv", "cohort budget panel policy replicate")
    old = indexed(PREVIOUS / "policies.csv", "cohort budget panel policy")
    new = indexed(target / "policies.csv", "cohort budget policy")
    sizes = [len(seed_rows), len(old), len(new)]
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(name.partition(":")[0], []).append(i)

    def prior(record, mean):
        a, b, c, score, top = mean
        close(
            fields(record, "success regret first_regret later_regret"),
            [score, top - score, a, b + c],
            "previous study",
        )

    for key, (raw, denom) in values.items():
        means = raw.sum(axis=1) / (raw.shape[1] * denom)
        for i, name in enumerate(names):
            mode, _, seed = name.partition(":")
            prior(seed_rows.pop((*key, mode, seed)), means[i])
        for mode, ids in groups.items():
            expected = means[ids].mean(axis=0)
            prior(old.pop((*key, mode)), expected)
            if key[-1] == "study":
                record = new.pop((*key[:2], mode))
                close(
                    fields(record, "first middle last success reference"), expected, "handoff means"
                )
    require(not seed_rows and not old and not new, "unexpected policy rows")
    return dict(zip(("old_seedwise", "old_policies", "policies"), sizes, strict=True))


def check_suffix(names, h):
    """Compare published last-step repairs on the overlapping policies and panels."""
    traces = indexed(SUFFIX / "traces.csv", "cohort budget arm policy seed")
    trials = 0
    for (cohort, budget, arm, policy, seed), row in traces.items():
        actor = names.index(policy + (":" + seed if seed else ""))
        arr = h[cohort, arm, int(budget)][actor]
        end = arr.sum(axis=0, dtype=np.int64)
        require(int(row["trials"]) == len(arr) * 16, "suffix denominator")
        require(
            int(row["certified"]) == end[-1] and int(row["repaired"]) == end[-2], "suffix repair"
        )
        trials += int(row["trials"])
    primary = indexed(SUFFIX / "frontier.csv.gz", "seed system")
    expected = {
        (n.partition(":")[2], f"optics-{i:05d}")
        for n in names
        if n.startswith("smol:")
        for i in range(320)
    }
    require(primary.keys() == expected and len(traces) == 876, "historical panel coverage")
    gained = 0
    for (seed, system), row in primary.items():
        ix = names.index(f"smol:{seed}"), int(system.removeprefix("optics-"))
        before, after = 0, 0
        for arm in ("left", "right"):
            for b in (3, 4):
                arr = h["optics", arm, b][ix]
                before += int(arr[-1])
                after += int(arr[-2])
        require(
            before == int(row["before_id"]) + int(row["before_tie"]), "old primary certificates"
        )
        require(after == int(row["after_id"]) + int(row["after_tie"]), "old primary repair")
        gained += after - before
    return {
        "trace_groups": len(traces),
        "trials": trials,
        "seed_systems": len(primary),
        "primary_repaired_gain": gained,
    }


@cache
def samples():
    """Keep drawn system indices rather than tabulating system multiplicities."""
    rng = np.random.default_rng(81281)
    seeds = rng.integers(12, size=(10_000, 12))
    systems = rng.integers(320, size=(10_000, 320))
    weights = (seeds[:, :, None] == np.arange(12)).sum(axis=1, dtype=np.int32)
    return weights, systems


def crossed(delta):
    """Integer sums over the Cartesian product of bootstrap seeds and systems."""
    require(
        delta.shape == (12, 320, 4) and np.max(np.abs(delta)) <= 64, "primary contrast dimensions"
    )
    weights, systems = samples()
    sums = np.empty((10_000, 4), dtype=np.int64)
    for start in range(0, 10_000, 500):
        part = slice(start, start + 500)
        by_system = (weights[part] @ delta.reshape(12, -1)).reshape(500, 320, 4)
        chosen = np.take_along_axis(by_system, systems[part, :, None], axis=1)
        sums[part] = chosen.sum(axis=1, dtype=np.int64)
    require(np.all(sums[:, :3].sum(axis=1) == sums[:, 3]), "inconsistent resampling")
    return np.sort(sums, axis=0)


def endpoints(ordered, denominator, tail=40):
    """Exact linear interpolation between empirical order statistics."""
    lo, r = divmod(len(ordered) - 1, tail)

    def interpolate(x):
        return Fraction((tail - r) * int(x[lo]) + r * int(x[lo + 1]), tail * denominator)

    return (interpolate(ordered), interpolate(ordered[::-1]))


def compare_contrasts(target, run, spec, names, values):
    new = indexed(target / "contrasts.csv", "cohort budget a b stage")
    old = indexed(PREVIOUS / "contrasts.csv", "cohort budget a b")
    size = len(new)
    previous = intervals = 0
    primary = []

    def select(method):
        if method in ("entropy", "rollout"):
            return [names.index(method)] * len(run["seeds"])
        return [names.index(f"{method}:{s}") for s in run["seeds"]]

    for cohort, cfg in spec.items():
        for budget in ("3", "4", "avg"):
            counts, denom = values[cohort, budget, "study"]
            for method in CONTROLS:
                key = cohort, budget, "smol", method
                delta = counts[select(method), :, :4] - counts[select("smol"), :, :4]
                delta[:, :, 3] *= -1
                require(np.all(delta[:, :, :3].sum(-1) == delta[:, :, 3]), "contrast decomposition")
                sums = delta.sum(axis=1, dtype=np.int64)
                scale = denom * cfg["count"]
                norm = scale * len(run["seeds"])
                by_seed = sums / scale
                total = sums.sum(axis=0)
                if cohort == "optics":
                    ordered = crossed(delta)
                if key in old:
                    prev = old[key]
                    previous += 1
                    close(prev["diff"], total[3] / norm, "original success contrast")
                    close(prev["by_seed"].split(), by_seed[:, 3], "original seeds", 1e-12)
                    if cohort == "optics":
                        tail = 80 if prev["level"] == "0.975" else 40
                        close(
                            fields(prev, "lo hi"),
                            endpoints(ordered[:, 3], norm, tail),
                            "original interval",
                        )
                for j, stage in enumerate(STAGES):
                    row = new.pop((*key, stage))
                    require(
                        int(row["seeds"]) == 12 and int(row["systems"]) == cfg["count"],
                        "contrast roster",
                    )
                    close(row["diff"], total[j] / norm, "contrast")
                    close(row["by_seed"].split(), by_seed[:, j], "contrast by seed")
                    pos = int((sums[:, j] > 0).sum())
                    require(int(row["positive"]) == pos, f"seed signs {key} {stage}")
                    if cohort == "optics":
                        limits = endpoints(ordered[:, j], norm)
                        require(row["level"] == "0.95", "descriptive level")
                        close(fields(row, "lo hi"), limits, "crossed interval")
                        intervals += 1
                        if budget == "avg":
                            primary.append([method, stage, int(total[j]), pos, *map(str, limits)])
                    else:
                        require(
                            not any(row[x] for x in ("level", "lo", "hi")), "unexpected interval"
                        )
    require(not new and size == 660 and intervals == 60 and previous == 61, "incomplete contrasts")
    return {
        "contrasts": size,
        "prior_contrasts": previous,
        "crossed_intervals": intervals,
        "primary_denominator": 245760,
        "primary_fields": ["control", "stage", "gain_rows", "positive", "lo", "hi"],
        "primary": primary,
    }
