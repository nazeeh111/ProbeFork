"""Independent float64 losses, report counts and calibration diagnostics."""

import numpy as np

from .records import POLICIES, check

GRID = np.geomspace(0.25, 4.0, 81, dtype=np.float64)
EDGES = np.arange(1, 10) / 10
DOMAINS = ("fit_circuit", "fit_optics")


class Scores:
    """Rotate the maximum logit to class zero, retaining the other two in cyclic order."""

    def __init__(self, logits, truth):
        self.logits = logits
        self.pred = logits.argmax(axis=-1)
        i = self.pred[..., None] + np.arange(3)
        rotated = np.take_along_axis(logits, i % 3, axis=-1)
        self.x = rotated[..., 0] - rotated[..., 1]
        self.y = rotated[..., 0] - rotated[..., 2]
        self.gap = rotated[..., 0] - np.take_along_axis(logits, truth[..., None], -1)[..., 0]
        self.target = (truth - self.pred) % 3

    def losses(self, t, which="both"):
        a, b = np.exp(-self.x / t), np.exp(-self.y / t)
        if which != "brier":
            nll = np.log1p(a + b) + self.gap / t
            if which == "nll":
                return nll
        maximum = 1 / (1 + (a + b))
        brier = (
            (maximum - (self.target == 0)) ** 2
            + (a * maximum - (self.target == 1)) ** 2
            + (b * maximum - (self.target == 2)) ** 2
        )
        if which == "brier":
            return brier
        check((self.logits / t).argmax(axis=-1) == self.pred, "temperature changed verdict")
        return brier, nll, maximum

    def curve(self, which, temperatures=GRID):
        # One row per instrument. Always keep both arms, budgets and all hidden names.
        return np.column_stack([self.losses(t, which).mean(axis=-1) for t in temperatures])


def fit_table(reports):
    return np.array(
        [
            [Scores(z, y).curve("nll") for z, y in zip(s, t, strict=True)]
            for s, t in zip(reports.logits, reports.truth, strict=True)
        ]
    )


def point_fits(tables, seeds, original):
    """Tables have axes calibration domain, policy, reader, system and grid point."""
    averages = tables.mean(axis=-2)
    winners = np.argmin(averages, axis=-1)
    scales = {
        "unit": np.ones(len(seeds)),
        "original": original,
        "fixed": np.full(len(seeds), 1.5),
    }
    fitted = []
    for d, domain in enumerate(DOMAINS):
        for p, policy in enumerate(POLICIES):
            scales[f"{domain}/{policy}"] = GRID[winners[d, p]]
            for s, seed in enumerate(seeds):
                i = winners[d, p, s]
                objective = averages[d, p, s]
                gap = np.partition(objective, 1)[1] - objective[i]
                fitted.append(
                    {
                        "seed": seed,
                        "cohort": domain,
                        "policy": policy,
                        "index": int(i),
                        "temperature": float(GRID[i]),
                        "nll": float(objective[i]),
                        "gap": float(gap),
                        "tied": int((objective == objective[i]).sum()),
                    }
                )
    return winners, scales, fitted


def outcomes(y, pred, exact, accepted):
    """Verdict correctness, membership and report validity have different sample spaces."""
    correct = y == pred
    positive = pred != 2
    warranted = y != 2
    return {
        "correct": correct,
        "wrong_set": ~exact,
        "wrong_set_and_verdict": ~exact & ~correct,
        "witness_only_failure": exact & correct & ~accepted,
        "accepted": accepted,
        "accepted_positive": accepted & positive,
        "positive": positive,
        "warranted": warranted,
        "unsupported_verdict": positive & ~correct,
        "overclaim": positive & ~warranted,
        "wrong_positive_type": positive & warranted & ~correct,
        "invalid_positive": positive & ~accepted,
        "missed_positive": ~positive & warranted,
        "lost_certificate": warranted & ~accepted,
        "refusal": ~positive,
        "invalid_refusal": ~positive & ~accepted,
        "errors": ~correct,
    }


def confidence_bins(conf, correct):
    bins = np.searchsorted(EDGES, conf.ravel(), side="right")
    counts = np.bincount(bins, minlength=10)
    hits = np.bincount(bins[correct.ravel()], minlength=10)
    mass = np.bincount(bins, weights=conf.ravel(), minlength=10)
    return {"n": counts.tolist(), "correct": hits.tolist(), "mass": mass.tolist()}


def ece(bins):
    return float(np.abs(np.array(bins["correct"]) - bins["mass"]).sum() / sum(bins["n"]))


def summarize(scores, outcomes_, cost, t):
    brier, nll, conf = scores.losses(t)
    high = conf >= 0.95
    counts = {name: int(np.count_nonzero(mask)) for name, mask in outcomes_.items()}
    counts.update(
        {
            "confident_" + name: int(np.count_nonzero(mask & high))
            for name, mask in outcomes_.items()
        }
    )
    counts["confident"] = int(high.sum())
    counts["charge"] = int(cost.sum())
    counts["verdict_tie"] = int(((scores.x == 0) | (scores.y == 0)).sum())
    counts["near_cutoff"] = int((np.abs(conf - 0.95) <= 1e-12).sum())
    closest = np.rint(conf * 10)
    edge = (closest >= 1) & (closest <= 9)
    counts["near_bin_edge"] = int((edge & (np.abs(conf - closest / 10) <= 1e-12)).sum())
    bins = confidence_bins(conf, outcomes_["correct"])
    return {
        "n": conf.size,
        "counts": counts,
        "bins": bins,
        "ece": ece(bins),
        "brier": float(brier.mean()),
        "nll": float(nll.mean()),
        "accuracy": counts["correct"] / conf.size,
        "mean_charge": counts["charge"] / conf.size,
    }


def pool(rows):
    """Pool aligned bins before taking the absolute value of each calibration gap."""
    counts = {name: sum(r["counts"][name] for r in rows) for name in rows[0]["counts"]}
    bins = {
        field: np.sum([r["bins"][field] for r in rows], axis=0).tolist()
        for field in ("n", "correct", "mass")
    }
    n = sum(r["n"] for r in rows)
    return {
        "n": n,
        "counts": counts,
        "bins": bins,
        "ece": ece(bins),
        "brier": sum(r["brier"] * r["n"] for r in rows) / n,
        "nll": sum(r["nll"] * r["n"] for r in rows) / n,
        "accuracy": counts["correct"] / n,
        "mean_charge": counts["charge"] / n,
    }


def evaluate(key, reports, seeds, scales):
    for p, policy in enumerate(POLICIES):
        collected = {name: [] for name in scales}
        for s, seed in enumerate(seeds):
            k = (p, s)
            scores = Scores(reports.logits[k], reports.truth[k])
            masks = outcomes(reports.truth[k], scores.pred, reports.exact[k], reports.accepted[k])
            for name, values in scales.items():
                row = summarize(scores, masks, reports.spent[k], values[s])
                collected[name].append(row)
                yield dict(cohort=key, policy=policy, scale=name, seed=seed, **row)
        for name, rows in collected.items():
            yield dict(cohort=key, policy=policy, scale=name, seed=None, **pool(rows))
