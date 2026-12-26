"""Rational cohort means and linear percentile intervals over crossed resamples."""

from fractions import Fraction as F
from hashlib import sha256
import numpy as np

from . import ACTORS, CLASSICAL, GOALS, require
from .evidence import MEASURES

PRIMARY = (
    ("specimen", "assisted"),
    ("own", "informed"),
    ("specimen", "joint"),
    ("specimen", "masked"),
)
SECONDARY = (
    ("specimen", "initial"),
    ("own", "initial"),
    ("partner", "own"),
    ("specimen", "rollout"),
    ("specimen", "entropy"),
    ("specimen", "edge"),
    ("specimen", "specimen_opt"),
    ("assisted", "assisted_opt"),
    ("joint", "joint_opt"),
    ("own", "specimen"),
    ("specimen", "fixed"),
)


class Resamples:
    def __init__(self, pilot):
        self.size = 64 if pilot else 20000
        self.generator = np.random.PCG64(250152)
        self.literal = np.random.default_rng(250152)
        self.carry = np.array([], np.uint32)

    def draw(self, n):
        """Replicate the prescribed bounded integers from successive 32-bit words."""
        out = np.zeros(self.size * n, np.uint16)
        pos = 0
        while n > 1 and pos < len(out):
            count = len(out) - pos
            extra = (count - len(self.carry) + 1) // 2
            u = self.generator.random_raw(extra).astype("<u8", copy=False).view("<u4")
            words = np.concatenate((self.carry, u))
            self.carry = words[count:]
            product = words[:count].astype(np.uint64) * n
            high = (product >> 32).astype(np.uint16)
            remainder = (1 << 32) % n
            if remainder:
                high = high[(product & 0xFFFFFFFF) >= remainder]
            out[pos : pos + len(high)] = high
            pos += len(high)
        result = out.reshape(self.size, n)
        plan = self.literal.integers(0, n, result.shape, dtype=np.int64)
        require(np.array_equal(result, plan), "bootstrap stream discrepancy", n)
        return result


def selector(data, seeds):
    out = {}
    for i, label in enumerate(CLASSICAL):
        tag = label + "_opt" if label in GOALS else label
        out[tag] = data[i : i + 1]
    for i, mode in enumerate(ACTORS):
        out[mode] = data[len(CLASSICAL) + i :: len(ACTORS)]
        require(len(out[mode]) == len(seeds), "incomplete optimization seeds")
    return out


def score_row(values):
    den = 64 * int(np.prod(values.shape[:-1]))
    counts = values.reshape(-1, len(MEASURES)).sum(axis=0, dtype=np.int64)
    return {label: str(F(int(v), den)) for label, v in zip(MEASURES, counts, strict=True)}


def methods(groups, seeds):
    for name, block in groups.items():
        averaged = score_row(block)
        total = F(averaged["spent"])
        averaged["yield_per_test"] = str(F(averaged["specimen"]) / total) if total else ""
        ids = seeds if name in ACTORS else ("",)
        yield name, averaged, {str(seed): score_row(v) for seed, v in zip(ids, block, strict=True)}


def quantile(ordered, denominator, fraction):
    position = (len(ordered) - 1) * fraction
    j = int(position)
    remain = position - j
    value = F(int(ordered[j]), denominator)
    if remain:
        value += remain * F(int(ordered[j + 1]) - int(ordered[j]), denominator)
    return str(value)


def contrasts(key, groups, rng):
    runs, systems = groups["specimen"].shape[:2]
    a = rng.draw(runs)
    b = rng.draw(systems)
    weights = np.zeros((rng.size, runs), np.int32)
    np.add.at(weights, (np.arange(rng.size)[:, None], a), 1)
    rows = []
    for x, y in PRIMARY + SECONDARY:
        primary = key == "aperture" and (x, y) in PRIMARY
        delta = groups[x][:, :, 0] - groups[y][:, :, 0]
        require(
            delta.dtype == np.int32
            and delta.shape == (runs, systems)
            and np.max(np.abs(delta)) <= 64
            and not (delta % 2).any(),
            "invalid contrasts",
        )
        # Resample complete seeds, then use the actual system indices, with
        # repetitions. No independent resampling of the two methods or worlds.
        means = np.einsum("ij,jk->ik", weights, delta, dtype=np.int32)
        sampled = np.take_along_axis(means, b, axis=1).sum(axis=1, dtype=np.int64)
        for j in (0, rng.size // 2, -1):
            require(delta[np.ix_(a[j], b[j])].sum() == sampled[j], "crossed resample")
        sampled.sort()
        den = 64 * runs * systems
        tail = F(1, 160) if primary else F(1, 40)
        signals = delta.sum(axis=1)
        rows.append(
            {
                "left": x,
                "right": y,
                "primary": primary,
                "coverage": str(1 - 2 * tail),
                "difference": str(F(int(delta.sum()), den)),
                "low": quantile(sampled, den, tail),
                "high": quantile(sampled, den, 1 - tail),
                "positive": int(np.sum(signals > 0)),
                "negative": int(np.sum(signals < 0)),
                "ties": int(np.sum(signals == 0)),
            }
        )
    return rows, [sha256(idx.astype("<u2", copy=False)).hexdigest() for idx in (a, b)]


def oracle_row(estimates):
    n = len(estimates["specimen"])
    summary = {name: str(F(int(values.sum()), n * 32)) for name, values in estimates.items()}
    for k, a, b in (
        ("incompatible", "specimen", "high"),
        ("cheap_incompatible", "specimen", "cheap_high"),
        ("any_loss", "specimen", "low"),
        ("assisted_gain", "assisted", "specimen"),
    ):
        summary[k] = int(np.count_nonzero(estimates[a] > estimates[b]))
    return summary


def assess(key, seeds, units, oracle, rng):
    groups = selector(units, seeds)
    effects, streams = contrasts(key, groups, rng)
    rows = {}
    detail = {}
    for name, mean, each in methods(groups, seeds):
        rows[name] = mean
        detail[name] = each
    return dict(
        optima=oracle_row(oracle), effects=effects, summary=rows, detail=detail, streams=streams
    )
