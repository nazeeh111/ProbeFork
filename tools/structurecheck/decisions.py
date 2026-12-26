"""From frozen coefficients and raw optical words to individual public verdicts."""

from fractions import Fraction
from hashlib import sha256

import numpy as np

from tools.placementreplay.inputs import scalar
from tools.refinecheck.copies import decisions, replay
from tools.refinecheck.search import Head, Search

from . import COPIES, METHODS, POPULATIONS, SEEDS, equal, fingerprint, require

BASELINES = {"hand": (3.0, 1.0, -2.0), "flat": (3.0, 0.0, -1.0)}


def load_models(folder):
    fitted = [f"{m}-{t}-{s}" for m in METHODS for t in POPULATIONS for s in SEEDS]
    require({p.stem for p in folder.glob("*.npz")} == set(fitted), "fit roster")
    models = []
    for key in fitted:
        with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
            require(sorted(z.files) == ["bias", "weight"], key, "fit fields")
            w, b = z["weight"], z["bias"]
            require(w.shape == (1, 2) and b.shape == (1,), key, "fit dimensions")
            require(w.dtype == b.dtype == np.float64, key, "fit precision")
            require(np.isfinite(w).all() and np.isfinite(b).all(), key, "nonfinite fit")
            models.append(Head.make(key, (*w[0].tolist(), b.item())))
    for seed in SEEDS:
        models.append(Head.make(f"initial-{seed}", tuple(scalar(seed, 0.05).tolist())))
    models.extend(Head.make(k, v) for k, v in BASELINES.items())
    return models


def signs(models):
    # Verify every nonempty cell up to 16 names, including multiplicities that
    # need not be reachable after exact duplication. Use exact binary ratios.
    signs = np.zeros((2, len(models), 33, 17), dtype=bool)
    certified = np.empty((2, len(models)), dtype=bool)
    for i, d in enumerate(COPIES):
        for j, model in enumerate(models):
            exact = True
            for n in range(1, 17):
                for mass in range(n, 2 * d * n + 1):
                    positive = model.signed(mass, n)
                    exact &= positive == (n == 1)
                    if mass % d == 0 and mass >= d * n:
                        signs[i, j, mass // d, n] = positive
            require(exact == model.certified(2 * d), "certificate", model.label, d)
            certified[i, j] = exact
    return signs, certified


def fixed_scores():
    # Identical columns force both settings of each name to survive together.
    # Checking all 16 possible nonempty sizes covers all hypothetical cells.
    scores = []
    for a, b, c in BASELINES.values():
        scores.append([Fraction(int(a), 2 * n) + int(b) + int(c) for n in range(1, 17)])
    require(scores[0] == scores[1], "Fixed identity")
    return [str(v) for v in scores[0]]


def rollout(rows, columns, models, seed=261412):
    """One unrounded search over both copy counts, with a shared priority per pair."""
    pairs, count = len(rows), len(models)
    size = (2 * pairs, count)
    equal(columns.shape, (2 * pairs, 2, 7), "physical inputs")
    rng = np.random.default_rng(seed)
    shared = {
        "ids": np.array([r["id"] for r in rows]),
        "roster": np.array([p.label for p in models]),
        "priority": np.repeat([rng.permutation(7) for _ in rows], 2, axis=0).astype(np.int8),
        "forced": np.empty((pairs, 2, 7), dtype=np.int16),
        "columns": columns,
    }
    runs = [
        dict(
            **shared,
            actions=np.empty((*size, 7), dtype=np.int8),
            live=np.empty((*size, 32), dtype=np.uint32),
            spent=np.empty((*size, 32), dtype=np.uint8),
            specimen=np.empty((*size, 32), dtype=bool),
            positive=np.empty((*size, 32), dtype=bool),
        )
        for _ in COPIES
    ]
    sign, certified = signs(models)
    maxima = sha256()
    for j, block in enumerate(columns):
        packed = tuple(int(a) | (int(b) << 16) for a, b in zip(*block, strict=True))
        graph = Search(16, packed, 3)
        forced = [v[0] for v in graph.openings]
        equal(forced, rows[j // 2]["forced"][j % 2], "exact prices", j)
        shared["forced"][j // 2, j % 2] = forced
        masks = graph.choices(models, COPIES, full_only=True)
        for key in sorted(masks):
            maxima.update(masks[key].tobytes())
        trees, _ = decisions(graph, masks, shared["priority"][j])
        results = replay(packed, trees)
        live = results["live"]
        # A premature stop is legal only at the entire observed response class.
        full = np.array(
            [
                sum(
                    1 << i for i in range(32) if all(((c >> i) ^ (c >> w)) & 1 == 0 for c in packed)
                )
                for w in range(32)
            ],
            dtype=np.uint32,
        )
        require(((results["spent"] == 3) | (live == full)).all(), "early stop", j)
        require(((live & full) == full).all(), "excluded indistinguishable world", j)
        mass = np.bitwise_count(live)
        names = np.bitwise_count((live & 65535) | (live >> 16))
        require((names > 0).all() and (mass <= names * 2).all(), "name projection", j)
        for i, run in enumerate(runs):
            section = slice(i * count, (i + 1) * count)
            for key in ("actions", "spent", "live"):
                run[key][j] = results[key][section]
            public = names[section] == 1
            positive = sign[i, np.arange(count)[:, None], mass[section], names[section]]
            require(((public == positive) | ~certified[i, :, None]).all(), "false certificate", j)
            run["specimen"][j] = public
            run["positive"][j] = positive
    return runs, certified, maxima.hexdigest()


def summarize(runs, certified):
    forced = runs[0]["forced"]
    optimal = forced.max(axis=2).sum(axis=1)
    common = forced.sum(axis=1).max(axis=1)
    require((optimal > common).all(), "no opening conflict")
    total = {
        "common": int(common.sum()),
        "optimum": int(optimal.sum()),
        "prices": forced.size,
        "worlds": 64 * len(common),
    }
    groups = {f"{m}-{t}": len(SEEDS) for m in METHODS for t in POPULATIONS}
    groups.update(initial=len(SEEDS), hand=1, flat=1)
    for d, run, signs_ok in zip(COPIES, runs, certified, strict=True):
        opening = run["actions"][:, :, 0]
        require((opening >= 0).all(), "missing initial test")
        continuation = np.take_along_axis(forced.reshape(-1, 7), opening, axis=1)
        win = run["specimen"]
        positive = run["positive"]
        require((win.sum(axis=2) <= continuation).all(), "price exceeded")

        def worlds(a):
            return a.sum(axis=(0, 2))

        by_head = {
            "wins": worlds(win),
            "purchases": worlds(run["spent"]),
            "switches": (opening[::2] != opening[1::2]).sum(axis=0),
            "optimal_continuation": continuation.sum(axis=0),
            "certified": signs_ok.astype(int),
            "false_positive": worlds(positive & ~win),
            "false_negative": worlds(~positive & win),
            "gained_by_copy": worlds(win & ~runs[0]["specimen"]),
            "lost_by_copy": worlds(~win & runs[0]["specimen"]),
            "changed_root": (opening != runs[0]["actions"][:, :, 0]).sum(axis=0),
        }
        require(len(opening.T) == sum(groups.values()), "unexpected number of policies")
        grouped = {}
        i = 0
        for name, length in groups.items():
            grouped[name] = {k: int(v[i : i + length].sum()) for k, v in by_head.items()}
            i += length
        total[str(d)] = {
            "groups": grouped,
            "by_head": {k: v.tolist() for k, v in by_head.items()},
            "arrays": fingerprint(run),
        }
    return total
