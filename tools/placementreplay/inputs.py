"""Rebuild the prediction arrays and the deployable states of every estimator."""

import gzip
import json
from fractions import Fraction
from math import gcd, sqrt

import numpy as np

from tools.poolingreplay.inputs import gate_answers, optical_answers
from tools.unknownreplay import PROTOCOL as PREVIOUS
from tools.unknownreplay import TRAIN as NATURAL
from tools.unknownreplay.inputs import initial

from . import (
    DATA,
    FIT_CODE,
    FITS,
    METHODS,
    OLDER,
    PLAN,
    SAMPLED,
    SEEDS,
    STUDY,
    TRAIN,
    digest,
    logical,
    pin,
    require,
)


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as src:
        return [json.loads(x) for x in src]


def pools():
    """Reject overlap with either learning pool and between transfer instruments."""
    systems, signatures = set(), set()
    for path, expected in ((OLDER / "data", NATURAL), (DATA, TRAIN)):
        rows = records(path / "train.jsonl.gz")
        require(logical(rows) == expected, "training inputs", path)
        for r in rows:
            systems.add(r["system"])
            signatures.update(r["invariants"].values())
    require(len(systems) == 1536, "duplicate training instrument")
    return systems, signatures


def instrument(row):
    """Execute all three physical configurations before computing any feature."""
    obj = row["placement"]
    base = obj["base"]
    slot = obj["slot"]
    compute = gate_answers if base["domain"] == "circuit" else optical_answers
    series = []
    for k, (probe, flip) in zip(
        "xyz", (obj["arms"]["left"], obj["arms"]["right"], obj["alternative"]), strict=True
    ):
        tests = list(base["probes"])
        tests.insert(slot, probe)
        inverse = list(base["invert"])
        inverse.insert(slot, flip)
        mask = sum(x << i for i, x in enumerate(inverse))
        words = [compute(base["apparatus"], specimen, tests) ^ mask for specimen in base["hypotheses"]]
        cols = [sum((w >> j & 1) << i for i, w in enumerate(words)) for j in range(7)]
        require(cols == row["columns"][k] and len(words) == 16, "physical input", row["id"])
        series.append(cols)
    x, y, z = series
    require(
        sum(a != b for a, b in zip(x, y, strict=True)) == 1
        and sum(a != b for a, b in zip(x, z, strict=True)) == 1,
        "setup variation",
    )
    require((y[slot] ^ z[slot]).bit_count() == 4, "row exchange")
    return ((x, y), (x, z))


def cohort(key, exclusions):
    report, specs = pin()
    tag = "train" if key == "pilot" else key
    rows = records(DATA / (tag + ".jsonl.gz"))
    require(
        logical(rows) == report["generated"][tag]["logical"] and len(rows) == specs[tag]["count"],
        "cohort input",
        key,
    )
    if key == "pilot":
        rows = rows[:12]
    data = []
    for i, row in enumerate(rows):
        require(
            row["id"] == f"{tag}-{i:05d}" and row["placement"]["base"]["domain"] == specs[tag]["domain"],
            "instrument order",
        )
        if tag != "train":
            systems, signatures = exclusions
            require(
                row["system"] not in systems and signatures.isdisjoint(row["invariants"].values()),
                "train or transfer contamination",
                row["id"],
            )
            systems.add(row["system"])
            signatures.update(row["invariants"].values())
        data.extend(instrument(row))
    return (
        np.array([r["id"] for r in rows]),
        np.asarray(data, np.int64),
        np.array([r["forced"] for r in rows], dtype=np.int16),
    )


def scalar(seed, scale):
    # MT19937 CPU linear initialization, including the separate bias bound.
    words = np.random.RandomState(seed).randint(0, 2**32, (3, 2), dtype=np.uint64)
    u = (((words[:, 0] << 32) | words[:, 1]) % (1 << 53)).astype(np.float64)
    value = u * (2.0**-52) - 1
    w = sqrt(3) * (sqrt(2 / (1 + sqrt(5) ** 2)) / sqrt(2))
    return value * [w, w, 1 / sqrt(2)] * scale


def certificate(tag, weights):
    """Calculate exact rational signs and search the monotone cap by bisection."""
    a, b, c = [Fraction(float(v)) for v in weights]
    denominator = max(k.denominator for k in (a, b, c))
    integers = [int(k * denominator) for k in (a, b, c)]
    common = gcd(*integers) or 1

    def logit(s, r):
        return a / s + b * (2 * r) / s + c

    def wrong(m):
        for n in (1, 2):
            for copies in (1, m):
                s = n * copies
                if (logit(s, s - n) > 0) != (n == 1):
                    return s, s - n
        return None

    cap = None
    if wrong(1):
        cap = 0
    elif 2 * b + c:
        left, right = 1, 2
        while not wrong(right):
            left, right = right, 2 * right
        while left + 1 < right:
            mid = (left + right) // 2
            if wrong(mid):
                right = mid
            else:
                left = mid
        cap = left
    error = wrong(2)
    require((not error) == (cap is None or cap >= 2), "cap at two", tag)
    # All feasible cells of two settings and at most sixteen live names.
    legal = [(n + r, r) for n in range(1, 17) for r in range(n + 1)]
    failures = [(s, r) for s, r in legal if (logit(s, r) > 0) != (s - r == 1)]
    require((error in failures) if error else not failures, "witness", tag)
    mode, seed = tag.split("-")
    return dict(
        policy=mode,
        seed=int(seed),
        **dict(zip("abc", (k // common for k in integers), strict=True)),
        certified=not error,
        settings="unbounded" if cap is None else cap,
        failing_worlds=error[0] if error else "",
        failing_repeats=error[1] if error else "",
    )


def load_fit(folder, tag, shape):
    path = folder / "reports" / (tag + ".json")
    report = json.loads(path.read_bytes())
    for kind in ("fit", "training"):
        model = folder / kind / (tag + ".npz")
        require(digest(model) == report[kind], "fit hash", tag)
    with np.load(folder / "fit" / (tag + ".npz"), allow_pickle=False) as z:
        state = dict(z.items())
    require(set(state) == set(shape), "wrong parameters", tag)
    for key, x in state.items():
        require(
            x.dtype == np.float64 and x.shape == shape[key] and np.isfinite(x).all(),
            "fit layout",
            tag,
            key,
        )
    return state, report, digest(path)


def inventory(folder, pilot):
    """Finish checking every fit before a transfer case can enter the replay."""
    pin()
    seeds = (619,) if pilot else SEEDS
    steps = 8 if pilot else 384
    tags = {f"{mode}-{s}" for mode in FITS for s in seeds}
    for directory, ext in (("fit", "npz"), ("training", "npz"), ("reports", "json")):
        require({p.stem for p in (folder / directory).glob("*." + ext)} == tags, "fit roster", directory)
    source = {p: digest(STUDY / p) for p in FIT_CODE}
    bank, reports, exposure = {}, {}, []
    for prev, seed in enumerate(seeds, 25101):
        path = folder / f"draws/{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            draws = {k: z[k + "_indices"] for k in ("natural", "together", "apart")}
        require(
            all(x.shape == (steps, 32) and x.dtype == np.int64 for x in draws.values()),
            "sampling shape",
            seed,
        )
        require(
            np.array_equal(
                draws["apart"].reshape(-1, 2, 32).transpose(0, 2, 1), draws["together"].reshape(-1, 32, 2)
            ),
            "paired indices",
        )
        initial_net = {k[2:]: v for k, v in initial(seed).items() if k.startswith("0.")}
        net = {k: v.shape for k, v in initial_net.items()}
        previous = {k: v.shape for k, v in initial(prev).items()}
        for mode in METHODS:
            name = f"{mode}-{prev if mode == 'previous' else seed}"
            if mode.startswith("initial"):
                bank[name] = (
                    initial_net
                    if mode == "initial_net"
                    else scalar(seed, 1 if mode == "initial_default" else 0.05)
                )
                continue
            if mode == "previous":
                key = f"specimen-{prev}"
                state, rec, reports[name] = load_fit(OLDER, key, previous)
                require(
                    rec["config"]["protocol"] == PREVIOUS
                    and rec["config"]["seed"] == prev
                    and rec["config"]["mode"] == "specimen",
                    "prior control",
                )
                bank[name] = state
                continue
            scalar_head = {"weight": (1, 2), "bias": (1,)}
            state, info, reports[name] = load_fit(folder, name, net if mode == "net" else scalar_head)
            pcount = sum(x.size for x in state.values())
            cfg = dict(
                seed=seed,
                mode=mode,
                steps=steps,
                batch=32,
                pilot=pilot,
                draws=digest(path),
                parameters=pcount,
                natural=NATURAL,
                placement=TRAIN,
                source=source,
                protocol=PLAN,
            )
            require(cfg == info["config"], "fit configuration", name)
            bank[name] = state if mode == "net" else np.concatenate([state["weight"][0], state["bias"]])
            key = mode.removesuffix("_rl") if mode.startswith(("together", "apart")) else "natural"
            presentations = draws[key]
            n = len(np.unique(presentations if key == "natural" else presentations // 2))
            episodes = 2 * presentations.size if mode in SAMPLED else 0
            with np.load(folder / f"training/{name}.npz", allow_pickle=False) as z:
                spent = int((z["actions"] >= 0).sum()) if episodes else None
                require(spent == info["purchases"], "training purchases", name)
            require(all(0 < info[t] < float("inf") for t in ("cpu", "wall")), "recorded time")
            exposure.append(
                dict(
                    policy=mode,
                    seed=seed,
                    steps=steps,
                    presentations=presentations.size,
                    systems=n,
                    episodes=episodes,
                    purchases=spent,
                    parameters=pcount,
                    cpu=info["cpu"],
                    wall=info["wall"],
                )
            )
    signs = [
        certificate(k, x)
        for k, x in bank.items()
        if not isinstance(x, dict) and not k.startswith("masked-")
    ]
    return bank, reports, exposure, signs
