"""Check the report and all directional decisions against independent exact rates."""

from fractions import Fraction as Q
import json
import numpy as np

from tools.bindingreplay.tables import records

from . import MODES, PROTOCOL, SEEDS, native, require
from .rates import FIELDS, records as reconstructed
from .run import read_parts
from .statistics import panel, summary


def fit_log(folder, weights):
    columns = (
        "mode",
        "seed",
        "presentations",
        "updates",
        "episodes",
        "tests",
        "first32",
        "last32",
        "cpu",
        "elapsed",
        "weights",
    )
    pending = {(mode, s) for s in SEEDS for mode in MODES}
    count = len(pending)
    sampled_episodes = measurements = 0
    for row in records(folder, "training", columns):
        mode, s = row["mode"], int(row["seed"])
        require((mode, s) in pending, "unexpected training row")
        pending.remove((mode, s))
        name = f"{mode}-{s}"
        info = json.loads((folder / f"reports/{name}.json").read_bytes())
        require(
            float(row["cpu"]) == info["cpu"] > 0 and float(row["elapsed"]) == info["wall"] > 0,
            "training time",
        )
        require(weights[name + ".npz"] == row["weights"] == info["trained"], "training weights")
        with np.load(folder / f"training/{name}.npz", allow_pickle=False) as z:
            reward = z["reward"]
            require(
                reward.shape == (512, 64) and np.all((reward >= 0) & (reward <= 1)), "reward scale"
            )
            require(
                float(row["first32"]) == reward[:32].mean()
                and float(row["last32"]) == reward[-32:].mean()
                and info["mean"] == reward.mean(),
                "learning endpoints",
            )
            require(
                int(row["presentations"]) == reward.size and int(row["updates"]) == 512,
                "training exposure",
            )
            require(np.isfinite(z["loss"]).all() and np.isfinite(z["norm"]).all(), "finite updates")
            if mode in ("partner", "sampled"):
                require(
                    np.isin(reward, [0, 1]).all() and int(row["episodes"]) == reward.size,
                    "sampled exposures",
                )
                tests = int((z["tests"] >= 0).sum())
                require(tests == int(row["tests"]) == info["measurements"], "purchases")
                multiplier = reward - z["baseline"][:, None]
                if mode == "partner":
                    multiplier = multiplier - 0.5 * multiplier[:, np.arange(64) ^ 1]
                require(np.array_equal(multiplier, z["multiplier"]), "incorrect credit term")
                sampled_episodes += reward.size
                measurements += tests
            else:
                require(
                    "tests" not in z
                    and int(row["episodes"]) == 0
                    and not row["tests"]
                    and info["measurements"] is None,
                    "expected reward as interaction",
                )
                require(
                    np.allclose(z["loss"], -reward.mean(axis=1), rtol=0, atol=1e-15),
                    "expected objective",
                )
    require(not pending, "omitted training row")
    return {
        "fits": count,
        "presentations": count * 32768,
        "sampled_episodes": sampled_episodes,
        "sampled_purchases": measurements,
    }


def rates(folder, groups, *, pooled):
    stem = "policies" if pooled else "per_seed"
    cols = ("population", "size", "mode", "pool", "native", "seed")
    expected = {}
    for cohort, mass, mode, pool, seed, values in reconstructed(groups, pooled=pooled):
        direct = mode == "initial" or pool == "" or pool == native(mode)
        key = (cohort, str(mass), mode, pool, str(direct), seed)
        require(key not in expected, "duplicate rate")
        expected[key] = values
    count = len(expected)
    fields = (*cols, *FIELDS, *(x + "_exact" for x in FIELDS))
    for row in records(folder, stem, fields):
        key = tuple(row[k] for k in cols)
        require(key in expected, "unexpected rate", key)
        ref = expected.pop(key)
        for name in FIELDS:
            if name in ref:
                require(row[name + "_exact"] == str(ref[name]), "exact rate", key, name)
                require(float(row[name]) == float(ref[name]), "rate rendering", key, name)
            else:
                require(not row[name] and not row[name + "_exact"], "inapplicable paired outcome")
    require(not expected, "missing rate", stem)
    return count


def contrasts(folder, effects, *, crossed):
    stem = "crossed" if crossed else "contrasts"
    k = ("population", "a", "b")
    fields = (*k, "level", "mean", "exact", "lo", "hi")
    if not crossed:
        fields += ("primary", "passed", "positive", "tied", "negative", "by_seed")
    expected = {tuple(r[x] for x in k): r for r in effects}
    require(len(expected) == len(effects), "duplicate hypothesis")
    accepted = {}
    for row in records(folder, stem, fields):
        key = tuple(row[x] for x in k)
        require(key in expected, "unexpected comparison", key)
        ref = expected.pop(key)
        require(row["exact"] == ref["mean"], "wrong mean", key)
        for col in ("mean", "lo", "hi", "level"):
            require(
                abs(float(row[col]) - float(Q(ref[col]))) <= 5e-14, "incorrect interval", key, col
            )
        if not crossed:
            require(row["by_seed"].split() == ref["by_seed"], "wrong paired differences", key)
            require(
                all(int(row[c]) == ref[c] for c in ("positive", "tied", "negative")),
                "seed directions",
                key,
            )
            require(row["primary"] == str(ref["primary"]), "wrong hypothesis family")
            passed = ref["passed"]
            require(
                row["passed"] == ("" if passed is None else str(passed)), "directional test", key
            )
            if passed is not None:
                accepted[row["a"] + "-" + row["b"]] = passed
    require(not expected, "missing comparison")
    if not crossed:
        post = json.loads((folder / "tables/decision.json").read_bytes())
        require(
            post
            == dict(
                protocol=PROTOCOL,
                population="paired",
                resamples=60000,
                rng=240143,
                covered=float(Q(119, 120)),
                crossed_seed=240144,
                decisions=accepted,
            ),
            "decision table",
        )
    return len(effects)


def verify(folder, target, header):
    groups, all_rows, joint, streams = panel(list(read_parts(target, header)))
    require(
        summary(groups, all_rows, joint, streams) == header["statistics"], "inconsistent resampling"
    )
    return dict(
        training=fit_log(folder, header["weights"]),
        per_seed=rates(folder, groups, pooled=False),
        policies=rates(folder, groups, pooled=True),
        contrasts=contrasts(folder, all_rows, crossed=False),
        crossed=contrasts(folder, joint, crossed=True),
    )
