"""Aggregate named fixed-diagnosis transfer from verified choices and exact multiplicities."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.census import write_table
from experiments.merge import load
from experiments.strict.data import MODES as EXACT_MODES
from experiments.strict.data import SEEDS as EXACT_SEEDS

from .evaluate import MAIN, typed
from .graphs import SIZES, plan, require

ORIGINAL = ("init", "smol", "smol_init", *MAIN["modes"][1:])
EXTENDED = tuple("strict_" + m for m in ("initial", *EXACT_MODES))
GROUPS = ((ORIGINAL, tuple(MAIN["seeds"])), (EXTENDED, EXACT_SEEDS))
METRICS = ("opening", "success", "tests", "switch", "both", "margin", "realized")
ROSTER = ["entropy", "last", *(f"{m}:{s}" for modes, seeds in GROUPS for s in seeds for m in modes)]


def summarize_one(n, data):
    """Compute the integer numerators over arms, cases and all orderings."""
    q = data["q"]
    m = q.shape[1]
    w = data["weights"].astype(np.int64)
    p = math.factorial(m)
    best = q.max(1)[:, None]
    a, b = best[::2], best[1::2]
    common = (q[::2] + q[1::2]).max(1)
    require((common < a[:, 0] + b[:, 0]).all(), "nonconflict")
    names = data["names"].tolist()
    events = data["events"]
    require(names == ROSTER and events.shape == (len(names), len(q), p, 6), "unexpected roster")
    require(len(w) * 2 == len(q) and np.all(w > 0), "bad multiplicity")
    require(np.all(events[:, :, :, 4] >= events[:, :, :, 1]), "replanning lost expected value")
    result = {}
    for name, trace in zip(names, events, strict=True):
        for field, prefix in [(0, ""), (3, "step_")]:
            picked = trace[:, :, field]
            hits = trace[:, :, field + 1]
            cost = trace[:, :, field + 2]
            ceiling = np.take_along_axis(q, picked, axis=1)
            require(
                (hits <= ceiling).all() and (cost <= 3 * n).all() and (cost >= n).all(),
                "impossible record",
            )
            changed = picked[::2] != picked[1::2]
            both = (ceiling == best).reshape(-1, 2, p).all(1)
            if not field and name.split(":")[0] in (
                "smol_summary",
                "strict_restricted",
                "entropy",
                "last",
            ):
                require(not changed.any(), "restricted first choice switched")
            require(not (both & ~changed).any(), "shared optimal start")

            def cases(x):
                return int(x.reshape(-1, 2 * p).sum(1, dtype=np.int64) @ w)

            result[prefix + name] = {
                "success": cases(hits),
                "opening": cases(ceiling),
                "tests": cases(cost),
                "both": int(both.sum(1) @ w),
                "switch": int(changed.sum(1) @ w),
            }
    return {
        "mass": int(w.sum()),
        "orders": p,
        "results": result,
        "q": q,
        "weights": w,
        "features": data["features"][:, : len(q)],
        "fixed": data["fixed"],
        "cost": data["optimum_cost"],
    }


def information(label, records):
    total = sum(d["mass"] for d in records.values())
    values = Counter()
    lookup = [defaultdict(Counter), defaultdict(Counter)]
    coincidence = [0, 0]
    classes = 0
    for n, d in records.items():
        classes += len(d["weights"])
        for i, w in enumerate(d["weights"].tolist()):
            x, y = d["q"][2 * i : 2 * i + 2].tolist()
            unit = Fraction(w, 2 * n)
            values["shared"] += unit * max(a + b for a, b in zip(x, y, strict=True))
            values["random"] += unit * (sum(x) + sum(y)) / len(x)
            values["oracle"] += unit * (max(x) + max(y))
            values["fixed"] += unit * int(d["fixed"][2 * i : 2 * i + 2].sum())
            values["oracle_tests"] += unit * int(d["cost"][2 * i : 2 * i + 2].sum())
            for kind in (0, 1):
                codes = d["features"][kind, 2 * i : 2 * i + 2].tolist()
                if codes[0] == codes[1]:
                    coincidence[kind] += w
                for keys, forced in zip(codes, (x, y), strict=True):
                    state = lookup[kind][tuple(sorted(keys))]
                    for code, count in zip(keys, forced, strict=True):
                        state[code] += unit * count / keys.count(code)
    for key, groups in zip(("full", "restricted"), lookup, strict=True):
        values[key] = sum(max(row.values()) for row in groups.values())
    require(coincidence[1] == total, "restricted feature disclosure")
    require(
        values["random"] <= values["restricted"] <= values["shared"] < values["oracle"],
        "bad baseline",
    )
    require(values["restricted"] <= values["full"] <= values["oracle"], "bad information bound")
    info = {
        "rows": label,
        "ordered_pairs": total,
        "records": classes,
        "full_groups": len(lookup[0]),
        "restricted_groups": len(lookup[1]),
        "full_same": coincidence[0],
        "restricted_same": coincidence[1],
    }
    for k, r in values.items():
        info[k] = float(r / total)
        info[k + "_fraction"] = str(r / total)
    return info


def aggregate(label, records):
    info = information(label, records)
    total = info["ordered_pairs"]
    limit = Fraction(info["shared_fraction"])
    details = []
    groups = defaultdict(list)
    for name in next(iter(records.values()))["results"]:
        rates = Counter()
        for n, record in records.items():
            for key, value in record["results"][name].items():
                den = total * record["orders"] * (1 if key in ("switch", "both") else 2 * n)
                rates[key] += Fraction(value, den)
        rates.update(margin=rates["opening"] - limit, realized=rates["success"] - limit)
        method, _, s = name.partition(":")
        if not method.startswith("step_"):
            restricted = method in ("smol_summary", "strict_restricted", "entropy", "last")
            cap = Fraction(info["restricted_fraction" if restricted else "full_fraction"])
            require(rates["opening"] <= cap, "above feature ceiling")
        detail = {"rows": label, "policy": method, "seed": s}
        for k in METRICS:
            detail[k] = float(rates[k])
            detail[k + "_fraction"] = str(rates[k])
        details.append(detail)
        groups[method].append(rates)
    means = []
    for method, items in groups.items():
        rates = {k: float(sum(x[k] for x in items) / len(items)) for k in METRICS}
        means.append(dict(rows=label, policy=method, runs=len(items), **rates))
    return info, details, means


def comparisons(details, reference, resamples):
    values = {(row["policy"], row["seed"]): row for row in details}
    require(len(values) == len(details), "duplicate score row")
    for (modes, seeds), ix in zip(GROUPS, resamples, strict=True):
        if modes == ORIGINAL:
            contrasts = [("smol", b) for b in ("smol_standard", "smol_init", "smol_ordinary")]
        else:
            contrasts = [
                ("strict_together", "strict_apart"),
                ("strict_together", "strict_replaced"),
                ("strict_paired", "strict_together"),
                ("strict_paired", "strict_initial"),
            ]
        for base in modes:
            for control in [base, "shared", "step_entropy"]:
                contrasts.append(("step_" + base, control))

        def rate(name, seed):
            if name == "shared":
                return reference["shared"]
            return values[name, "" if name == "step_entropy" else str(seed)]["success"]

        for a, b in contrasts:
            delta = np.array([rate(a, s) - rate(b, s) for s in seeds])
            lo, hi = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
            yield dict(
                rows=reference["rows"],
                metric="success",
                a=a,
                b=b,
                diff=float(delta.mean()),
                level=0.95,
                lo=float(lo),
                hi=float(hi),
                positive=int((delta > 0).sum()),
                equal=int((delta == 0).sum()),
                by_seed=" ".join(map(str, delta.tolist())),
            )


def checked_load(folder, section, name, pinned):
    path = folder / section / name
    archive = load(path)
    require(typed(archive) == pinned[section][name], f"typed content differs for {name}")
    return archive


def run(folder, check=False):
    meta = json.loads((folder / "evaluation.json").read_bytes())
    require(meta["protocol"] == plan(), "protocol changed")
    records = {}
    out = defaultdict(list)
    rng = np.random.default_rng(398729)
    resamples = [rng.integers(12, size=(20000, 12)) for _ in GROUPS]
    for section, sizes in SIZES.items():
        scores = checked_load(folder, section, "logits.npz", meta)
        require(scores["names"].tolist() == ROSTER[2:], "logit roster differs")
        for n in sizes:
            data = checked_load(folder, section, f"rows{n}.npz", meta)
            records[n] = summarize_one(n, data)
            print("Reconstructed", n, "rows", flush=True)
            del data
    for label, members in [
        ("six", {n: records[n] for n in SIZES["six"]}),
        *((str(n), {n: r}) for n, r in records.items()),
    ]:
        info, details, means = aggregate(label, members)
        if label == "six":
            require(
                info["ordered_pairs"] == 1520640 and info["records"] == 150, "incomplete census"
            )
        out["information"].append(info)
        out["per_seed"].extend(details)
        out["policies"].extend(means)
        out["contrasts"].extend(comparisons(details, info, resamples))
    dest = folder / "tables"
    dest.mkdir(exist_ok=True)
    for name, rows in out.items():
        target = dest / f"{name}.csv"
        require(not check or target.is_file(), "absent table")
        write_table(rows, target)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check)
