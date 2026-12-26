"""Cross the four sampled axes while preserving pairing within every system."""

import numpy as np

from .records import check
from .scores import GRID, Scores

AXES = ("seeds", "fit_circuit", "fit_optics", "optics")
N_DRAWS = 20000
REQUIRED = ((0, 0), (0, 1), (1, 1))  # (calibration domain, policy) CS, CR, OR
CONTRASTS = (
    "S1-SCS",
    "SCR-SCS",
    "SOR-SCS",
    "SCR-SCS+RCS-RCR",
)


def multiplicities(indices):
    """Encode a bootstrap sample as exact integer weights for float64 products."""
    draws, width = indices.shape
    out = np.empty((draws, width), dtype=np.float64)
    for start in range(0, draws, 512):
        group = indices[start : start + 512]
        key = group + width * np.arange(len(group))[:, None]
        out[start : start + len(group)] = np.bincount(key.ravel(), minlength=group.size).reshape(
            group.shape
        )
    return out


def weights(indices, sizes, draws=N_DRAWS):
    rng = np.random.default_rng(261303)
    for key, size in zip(AXES, sizes, strict=True):
        observed = indices[key]
        expected = rng.integers(0, size, (draws, size), dtype=np.int64)
        check(observed.dtype == np.int64 and np.array_equal(observed, expected), key + " draws")
        yield multiplicities(observed)


def effects(unit, scs, scr, sor, rcs, rcr):
    return np.stack([unit - scs, scr - scs, sor - scs, scr - scs + rcs - rcr], axis=-1)


def refit(tables, calibration):
    draws = len(calibration[0])
    nseed = tables.shape[2]
    chosen = np.empty((draws, nseed, len(REQUIRED)), dtype=np.uint8)
    diagnostic = []
    for position, (domain, policy) in enumerate(REQUIRED):
        for s in range(nseed):
            score = calibration[domain] @ tables[domain, policy, s]
            score /= calibration[domain].shape[-1]
            winner = score.argmin(axis=-1)
            chosen[:, s, position] = winner
            row = np.arange(draws)
            best = score[row, winner]
            score[row, winner] = np.inf
            margin = score.min(axis=-1) - best
            diagnostic.append(
                {
                    "fit": ("CS", "CR", "OR")[position],
                    "seed_index": s,
                    "min_gap": float(margin.min()),
                    "ties": int((margin == 0).sum()),
                    "near_ties": int((margin <= 1e-12).sum()),
                    "boundary": int(((winner == 0) | (winner == len(GRID) - 1)).sum()),
                }
            )
    return chosen, diagnostic


def crossed(reports, tables, winners, axes):
    readers, circuit, optics, target = axes
    draws, nseed = readers.shape
    selected, diagnostics = refit(tables, (circuit, optics))
    point = np.empty((nseed, 4), dtype=np.float64)
    refitted = np.zeros((draws, 4), dtype=np.float64)
    frozen = np.zeros_like(refitted)
    for s in range(nseed):
        single = np.array([winners[d, p, s] for d, p in REQUIRED])
        (unit,) = np.flatnonzero(GRID == 1.0)
        used = np.unique(np.r_[selected[:, s].ravel(), single, unit])
        test = []
        for p in (0, 1):
            scores = Scores(reports.logits[p, s], reports.truth[p, s])
            test.append(scores.curve("brier", GRID[used]))
        smol, random = test
        u, a, b, c = np.searchsorted(used, np.r_[unit, single])
        fixed_effect = effects(
            smol[:, u], smol[:, a], smol[:, b], smol[:, c], random[:, a], random[:, b]
        )
        point[s] = fixed_effect.mean(axis=0)
        # The same 320-system sample applies to all policies, scales and reader seeds.
        ws = readers[:, s, None]
        frozen += ws * (target @ fixed_effect)
        sm, rand = target @ smol, target @ random
        x, y, z = np.searchsorted(used, selected[:, s]).T
        row = np.arange(draws)
        refitted += ws * effects(
            sm[:, u], sm[row, x], sm[row, y], sm[row, z], rand[row, x], rand[row, y]
        )
    size = nseed * target.shape[1]
    return point, refitted / size, frozen / size, selected, diagnostics


def intervals(draws):
    low, high = np.quantile(draws, [1 / 160, 159 / 160], axis=0, method="linear")
    return [
        {
            "contrast": label,
            "low": float(a),
            "high": float(b),
            "direction": "positive" if a > 0 else ("negative" if b < 0 else "inconclusive"),
        }
        for label, a, b in zip(CONTRASTS, low, high, strict=True)
    ]
