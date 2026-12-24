"""Second, independent calculation of conditional variance under ideal sampling.

Construct path probabilities from unordered-prefix cells. Complex steps through
the entire path give score coordinates. Sum over the four joint evidence
outcomes, rather than using the baseline covariance expansion.
"""

import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from .common import HERE, SOURCE, SEEDS, BASES, require, check_log, get_pins, object_hash


class Paths:
    def __init__(self, arm, h):
        self.h = h
        # Build the seven tests directly, with two copies per repeated word.
        values = []
        for row in range(16):
            if row < 8:
                tag = 1
                a, b, c = 0, 0, 0
                x = row // 2 % 2
                e = row // 4
            else:
                tag = 0
                a, b, c = row % 2, row // 2 % 2, row // 4 % 2
                x = b ^ c
                e = a ^ x ^ (0 if arm else c)
            values.append([x, tag, a, b, c, x ^ tag, e])
        self.table = np.asarray(values)
        words = self.table @ (1 << np.arange(7))
        distance = np.array([i.bit_count() for i in range(128)])
        masks = np.arange(128)
        past = masks[distance < h]
        last = masks[distance == h]
        delta = words[:, None] ^ words[None, :]
        self.missed = distance[delta & past[:, None, None]]
        self.remaining = h - distance[past]
        self.available = (past[:, None] & (1 << np.arange(7))) == 0
        self.actions = np.asarray(list(permutations(range(7), h)))
        prefix = np.cumsum(1 << self.actions, axis=1)
        self.start = np.searchsorted(past, prefix - (1 << self.actions))
        self.end = np.searchsorted(last, prefix[:, -1])
        groups = distance[delta & last[:, None, None]]
        self.occupied = np.stack([(groups == k).any(2) for k in range(5)], 2)
        live = groups == 0
        self.n = live.sum(2)
        self.evidence = np.all(~live | (delta == 0), axis=2)
        ones = live @ self.table
        self.cut = np.minimum(ones, self.n[:, :, None] - ones)
        self.valid = np.concatenate(
            [(self.n == 1)[:, :, None], (self.evidence & (self.n > 1))[:, :, None], self.cut > 0], 2
        )

    def path(self, w):
        measure = np.zeros((*self.missed.shape[:2], 7), dtype=w.dtype)
        for k in (0, 1):
            attention = np.exp(self.missed * w[k])
            one = attention @ self.table
            zero = attention @ (1 - self.table)
            z = 4 * one * zero / (one + zero) ** 2
            measure += z * w[2 * self.remaining + k, None, None]
        normal = np.log((np.exp(measure) * self.available[:, None, :]).sum(2))
        lp = measure - normal[:, :, None]
        return lp[self.start, :, self.actions].sum(1)

    def integrate(self, w):
        selector = np.array(w["temperatures"] + sum(w["scales"], []), float)
        prob = np.exp(self.path(selector))
        np.testing.assert_allclose(prob.sum(0), 1, atol=5e-14, rtol=0)
        # The imaginary part through the complete log probability gives
        # the score. Queried actions on fixed paths never cross a mask.
        step = 1e-18
        directions = np.eye(10) * step * 1j
        score = np.stack(
            [self.path(selector + direction).imag / step for direction in directions], axis=2
        )
        np.testing.assert_allclose((prob[:, :, None] * score).sum(0), 0, atol=1e-12, rtol=0)
        odds = np.exp(w["membership"])
        set_chance = odds[0] / np.prod(1 + self.occupied * odds, axis=2)
        i, j, k, tie_coef, a, b, t = w["verdict"]
        outcomes = np.concatenate(
            [
                np.exp(i + j / self.n)[:, :, None],
                np.exp(k + tie_coef / self.n)[:, :, None],
                np.exp((a + b / self.n)[:, :, None] + t * self.cut),
            ],
            axis=2,
        )
        correct = set_chance * (outcomes * self.valid).sum(2) / outcomes.sum(2)
        p = correct[self.end]
        status = self.evidence[self.end]
        out = {}
        for bit, ok in product((0, 1), repeat=2):
            mass = prob * (status == bit) * (p if ok else 1 - p)
            avg = (mass[:, :, None] * score).sum(0)
            power = (mass * np.square(score).sum(2)).sum(0)
            out[bit, ok] = mass.sum(0), avg, power
        return out


def combine(first, second, t):
    first_mean = np.zeros((16, 10))
    second_mean = np.zeros((16, 10))
    first_norm = np.zeros(16)
    second_norm = np.zeros(16)
    cross = np.zeros(16)
    for a, ok, b, accepted in product((0, 1), repeat=4):
        left = a + ok * (1 + a) / 32 - t * b
        right = b + accepted * (1 + b) / 32 - t * a
        pm, mu, x = first[a, ok]
        pn, nu, y = second[b, accepted]
        first_mean += left * mu * pn[:, None]
        second_mean += right * nu * pm[:, None]
        first_norm += left**2 * x * pn
        second_norm += right**2 * y * pm
        cross += 2 * left * right * np.sum(mu * nu, axis=1)
    mean = first_mean + second_mean
    vx = first_norm - np.sum(first_mean**2, axis=1)
    vy = second_norm - np.sum(second_mean**2, axis=1)
    return mean, first_norm + second_norm + cross - np.sum(mean**2, axis=1), vx, vy


def run(root, reference):
    require(reference["seeds"] == list(SEEDS), "optimization seeds")
    peak = 0.0
    ratios = {}
    for h in (3, 4):
        lt, rt = Paths(0, h), Paths(1, h)
        names = {f"{base}-{op}" for base in BASES for op in ("priority", "paired")}
        section = reference["horizons"][str(h)]
        require(set(section) == names, "conditional moment roster")
        for name, expected in section.items():
            availability = []
            certificates = []
            logged = []
            detail = []
            for seed, fingerprint in zip(reference["seeds"], expected["policies"], strict=True):
                record = json.loads((root / "training" / f"{name}-{seed}.json").read_text())
                check_log(record, name, seed)
                require(object_hash(record["weights"]) == fingerprint, "changed checkpoint")
                a = lt.integrate(record["weights"])
                b = rt.integrate(record["weights"])
                for arm in (a, b):
                    availability.append(arm[1, 0][0] + arm[1, 1][0])
                    certificates.append(arm[1, 1][0])
                mu, base, x, y = combine(a, b, 0)
                alt, changed, tx, ty = combine(a, b, 1)
                opp, negative, _, _ = combine(a, b, -1)
                np.testing.assert_allclose(mu, alt, atol=1e-12, rtol=0)
                np.testing.assert_allclose(mu, opp, atol=1e-12, rtol=0)
                delta = changed - base
                left, right = tx - x, ty - y
                size = (negative + changed) * 0.5 - base
                alignment = (negative - changed) * 0.25
                pieces = np.stack(
                    [base, changed, left, right, delta - left - right, size, alignment], axis=1
                )
                detail.append(pieces)
                logged.append(pieces.mean(0))
            arr = np.asarray(logged)
            stats = np.asarray(detail)
            slope = stats[:, :, 1] - stats[:, :, 0]
            checks = dict(
                higher_rows=np.sum(slope > 1e-10),
                lower_rows=np.sum(slope < -1e-10),
                higher_seeds=np.sum(slope.mean(1) > 1e-10),
                lower_seeds=np.sum(slope.mean(1) < -1e-10),
                both_down_pair_up=np.sum((slope > 1e-10) & (stats[:, :, 2:4] < -1e-10).all(2)),
                both_up_pair_down=np.sum((slope < -1e-10) & (stats[:, :, 2:4] > 1e-10).all(2)),
            )
            require(expected["seed_rows"] == 192, "denominator")
            for key, val in checks.items():
                if val != expected[key]:
                    raise ValueError((h, name, key, val, expected[key]))
            err = max(
                np.max(np.abs(arr - np.array(expected["seed_means"]))),
                abs(np.mean(availability) - expected["mean_evidence"]),
                abs(np.mean(certificates) - expected["mean_certified"]),
            )
            old, new, la, lb, cross, base, align = arr.mean(0)
            pooled = dict(
                priority=old,
                paired=new,
                marginal_change=la + lb,
                cross=cross,
                conditional_common_t=align / base,
            )
            err = max(err, max(abs(expected[k] - v) for k, v in pooled.items()))
            if err > 2e-12:
                raise ValueError(f"drift {name} {h}: {err}")
            peak = max(peak, float(err))
            print(h, name, "max deviation", float(err), flush=True)
            ratios[f"{h}-{name}"] = dict(
                least=float(slope.mean(1).min()),
                largest=float(slope.mean(1).max()),
                reversal=int(checks["both_down_pair_up"]),
            )
    return dict(peak=peak, orders=2 * 16 * 48 * (210 + 840), rows=2 * 16 * 48, ranges=ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=SOURCE)
    parser.add_argument("--reference", type=Path, default=HERE / "moments.json")
    args = parser.parse_args()
    get_pins()
    answer = run(args.folder, json.loads(args.reference.read_text()))
    print(json.dumps(answer, indent=2, allow_nan=False))
