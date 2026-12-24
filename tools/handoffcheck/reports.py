"""Aggregate per system and recompute the three planned crossed resamples."""

import csv
from functools import partial

import numpy as np

from . import SEEDS, require
from .panels import read
from .policies import NAMES

PLANNED = (("ELX", "EEX", "avg"), ("ELX", "LLL", "avg"), ("ELD", "EED", 4))
PAIRS = (
    ("ELX", "EEX"),
    ("ELX", "LLL"),
    ("ELD", "EED"),
    ("ELX", "EIX"),
    ("ELX", "ECX"),
    ("ELX", "EOX"),
    ("ELX", "EEE"),
    ("ELX", "rollout"),
    ("ELX", "EED"),
    ("ELX", "ELD"),
    ("LLL", "EEE"),
    ("ELL", "LLL"),
    ("LLX", "LLL"),
    ("EEX", "EEE"),
    ("ELD", "rollout"),
)
GROUPS = {}
for i, name in enumerate(NAMES):
    GROUPS.setdefault(name.split(":")[0], []).append(i)


def intervals(deltas):
    """Take two index samples per draw, then explicitly select their Cartesian product.

    Units of 1/64 suffice for both arms, both budgets and 16 truths. Integer
    sums are exact until the final normalization and percentile interpolation.
    """
    x = np.array(deltas) * 64
    require(
        x.shape == (3, 12, 512) and np.equal(x, x.astype("i2")).all(),
        "wrong system or budget weights",
    )
    x = x.astype("i2")
    rng = np.random.Generator(np.random.PCG64(976121))
    seeds = rng.integers(12, size=(20000, 12))
    sample = np.empty((3, len(seeds)), dtype="i4")
    for start in range(0, len(seeds), 256):
        part = slice(start, start + 256)
        selected = x[:, seeds[part]].sum(2, dtype="i2")
        systems = rng.integers(512, size=selected.shape[1:])
        repeated = np.take_along_axis(selected, systems[None], axis=2)
        sample[:, part] = repeated.sum(2)
    sample.sort(axis=1)
    limits = []
    for a in (1, 119):
        i, r = divmod((len(seeds) - 1) * a, 120)
        limits.append(((120 - r) * sample[:, i] + r * sample[:, i + 1]) / (120 * 64 * 12 * 512))
    return np.stack(limits, axis=1)


def aggregate(arms):
    """Each entry of an output matrix represents one policy on one whole system."""
    out = {}
    for b in (3, 4):
        out[b] = {k: (v + arms[b, "right"][k]) / 2 for k, v in arms[b, "left"].items()}
    out["avg"] = {k: (v + out[4][k]) / 2 for k, v in out[3].items()}
    return out


def difference(data, a, b):
    return data["success"][GROUPS[a]] - data["success"][GROUPS[b]]


def checks(data):
    """Use both orders of the joint change and the common exact suffix.

    These decompositions are arithmetic consistency checks. They include
    changes to the histories a later rule encounters.
    """
    result = {}
    for budget, values in data.items():
        diff = partial(difference, values)

        joint = diff("ELX", "LLL")
        for path in ("LLX", "ELL"):
            require(
                np.array_equal(joint, diff("ELX", path) + diff(path, "LLL")),
                "joint change accounting",
            )
        initial = diff("ELD", "EED")
        e_loss = diff("EED", "EEX")
        l_loss = diff("ELD", "ELX")
        require(
            (e_loss >= 0).all()
            and (l_loss >= 0).all()
            and np.array_equal(initial + e_loss - l_loss, diff("ELX", "EEX")),
            "suffix accounting",
        )
        if budget == 3:
            require(not initial.any(), "three-purchase suffixes differ")
        result[str(budget)] = {
            f"{a}-{b}": float(diff(a, b).mean())
            for a, b in (
                ("ELX", "EEX"),
                ("ELX", "LLL"),
                ("ELX", "LLX"),
                ("LLX", "LLL"),
                ("ELX", "ELL"),
                ("ELL", "LLL"),
                ("ELD", "EED"),
                ("EED", "EEX"),
                ("ELD", "ELX"),
            )
        }
    return result


def contrast_table(sets):
    expected = {name: [] for name in ("policies", "seedwise", "contrasts", "differences")}
    main = sets["aperture"]
    bands = intervals([difference(main[h], x, y) for x, y, h in PLANNED])
    limits = dict(zip(PLANNED, bands, strict=True))
    for cohort, budgets in sets.items():
        for budget, values in budgets.items():
            base = {"cohort": cohort, "budget": budget}
            for policy, index in GROUPS.items():
                estimates = {k: v[index].mean(1) for k, v in values.items()}
                expected["policies"].append(
                    {
                        **base,
                        "policy": policy,
                        "models": len(index),
                        **{k: float(v.mean()) for k, v in estimates.items()},
                    }
                )
                for j, p in enumerate(index):
                    expected["seedwise"].append(
                        {
                            **base,
                            "policy": policy,
                            "seed": NAMES[p].partition(":")[2],
                            **{k: float(v[j]) for k, v in estimates.items()},
                        }
                    )
            for a, b in PAIRS:
                planned = cohort == "aperture" and (a, b, budget) in limits
                diff = difference(values, a, b).mean(1)
                head = dict(**base, method=a, control=b, planned=int(planned))
                for seed, amount in zip(SEEDS if len(diff) > 1 else ("",), diff, strict=True):
                    expected["differences"].append(
                        dict(**head, seed=seed, difference=float(amount))
                    )
                lo, hi = limits[a, b, budget] if planned else ("", "")
                expected["contrasts"].append(
                    dict(
                        **head,
                        replicates=len(diff),
                        difference=float(diff.mean()),
                        negative=int((diff < 0).sum()),
                        ties=int((diff == 0).sum()),
                        positive=int((diff > 0).sum()),
                        seed_min=float(diff.min()),
                        seed_max=float(diff.max()),
                        level=59 / 60 if planned else "",
                        low=float(lo) if planned else "",
                        high=float(hi) if planned else "",
                    )
                )
    return expected


def check_rows(actual, expected, name):
    require(len(actual) == len(expected), f"{name} row count")
    for j, (got, want) in enumerate(zip(actual, expected, strict=True)):
        require(set(got) == set(want), f"{name} columns")
        for field, target in want.items():
            obs = got[field]
            ok = (
                (abs(float(obs) - target) <= 1e-13)
                if isinstance(target, float)
                else obs == str(target)
            )
            require(ok, f"{name} row {j + 1} field {field}: {obs} expected {target}")


def verify(folder, sets, pools):
    for cohort, budgets in sets.items():
        actual = read(folder / f"{cohort}.npz")
        expected = {k: np.stack([budgets[b][k] for b in (3, 4)]) for k in budgets[3]}
        expected.update(
            ids=np.asarray([r["id"] for r in pools[cohort]]),
            policies=np.asarray(NAMES),
            budgets=np.asarray([3, 4]),
        )
        require(set(actual) == set(expected), f"{cohort} metric fields")
        for k, v in expected.items():
            require(
                v.dtype == actual[k].dtype and np.array_equal(actual[k], v),
                f"{cohort} joint contributions to {k}",
            )
    tables = contrast_table(sets)
    for k, rows in tables.items():
        with (folder / f"{k}.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            require(len(set(reader.fieldnames)) == len(reader.fieldnames), f"duplicated {k} labels")
            check_rows(list(reader), rows, k)
    return {
        "rows": {k: len(rows) for k, rows in tables.items()},
        "primary": [r for r in tables["contrasts"] if r["planned"]],
        "accounting": checks(sets["aperture"]),
    }
