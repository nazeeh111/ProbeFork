"""Design-only limits. No trained performance estimated.

A probe scorer common to both members can choose only certain pairs of first
actions when features repeat. Relax by allowing a new scorer per family and
optimal continuation. These are optimistic envelopes, not learnable effects.
"""

from itertools import product

from experiments.native import inputs

from .base import RESULTS, T, arrays, check, np


def feasible(left, right, a, b):
    x, y = left[a], right[b]
    if x in left[:a] or y in right[:b]:
        return False
    if x == y:
        return True
    if x in right and y in left:
        # The two features must tie. Neither can outrank the other via index.
        return y not in left[:a] and x not in right[:b]
    return True


def brute():
    # Exhaust all pairs of three-action panels on three features and every weak ranking.
    check = 0
    panels = list(product(range(3), repeat=3))
    for left, right in product(panels, repeat=2):
        observed = set()
        for rank in product(range(3), repeat=3):
            observed.add(tuple(max(range(3), key=lambda a: rank[p[a]]) for p in (left, right)))
        possible = {(a, b) for a, b in product(range(3), repeat=2) if feasible(left, right, a, b)}
        assert observed == possible
        check += 1
    return check


def ceiling(a, b, v, w, keys):
    rows = []
    for i, (left, right) in enumerate(zip(a, b)):
        fl = keys[0][i]
        fr = keys[1][i]
        choices = [
            int(left[j]) + int(right[k])
            for j in range(len(left))
            for k in range(len(right))
            if feasible(fl, fr, j, k)
        ]
        assert choices
        rows.append(max(choices))
    best = np.array(rows)
    assert np.all(best <= w)
    return dict(
        optimistic_advantage_pp=(best - v).mean() * 100 / 32,
        can_win=int((best > v).sum()),
        cannot_reach_common=int((best < v).sum()),
        can_reach_pair_optimum=int((best == w).sum()),
    )


def keys(cols, b):
    x, valid = inputs(16, cols, b)
    assert valid.all()
    short = np.sort(x[..., 2:4] * 16, axis=-1)
    repeated = ((x[..., 18:20] - x[..., 20:22]) * cols.shape[1]).round().sum(-1).clip(max=3)
    rich = np.concatenate([short, repeated[..., None]], axis=-1)

    def labels(z):
        return [[row.tobytes() for row in panel] for panel in z]

    return {
        "short": labels(short),
        "rich": labels(rich),
        "restricted": labels(x[..., [*range(20), 32, 33]]),
        "full": labels(x),
    }


def envelope(d):
    n = len(d)
    out = {}
    for seeds in (1, 12):
        rng = np.random.default_rng(81281)
        rng.integers(seeds, size=(10000, seeds))
        draw = rng.integers(n, size=(10000, n))
        upper = d[draw].mean(-1) * 100
        out[seeds] = dict(
            zeros=int((upper == 0).sum()), interval_95_pp=np.quantile(upper, [0.025, 0.975])
        )
    return {
        "gap_pp": d.mean() * 100,
        "positive_systems": int((d > 0).sum()),
        "no_opportunity_probability": float(np.mean(d == 0) ** n),
        "resamples": out,
    }


def main():
    report = {"feasibility_checks": brute(), "cohorts": {}}
    for name in ("optics", "stress-circuit", "stress-optics"):
        gaps = []
        case = {}
        for b in (3, 4):
            panels = [arrays(RESULTS / "paths" / f"{name}-{b}-{arm}.npz") for arm in T]
            a, z = [p["q"][:, 1:] for p in panels]
            v = (a + z).max(1)
            w = a.max(1) + z.max(1)
            gaps.append((w - v) / 32)
            ids = panels[0]["ids"]
            entry = dict(
                common_gap=envelope(gaps[-1]),
                disjoint_ids=ids[w > v].tolist() if name == "optics" else None,
            )
            left, right = [keys(p["columns"], b) for p in panels]
            for key in left:
                entry[key] = ceiling(a, z, v, w, (left[key], right[key]))
            case[b] = entry
        case[0] = envelope(np.mean(gaps, axis=0))
        report["cohorts"][name] = case
    check("bounds", report)


if __name__ == "__main__":
    main()
