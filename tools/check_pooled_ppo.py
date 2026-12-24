"""Replay the decision evidence of the two-device PPO example using only NumPy."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

# Published six-detector masks. The case order is physical and shared.
COMMON = (15945702, 16547064, 12611712, 8421120, 16744448)
COLS = {"A": (*COMMON, 7006805), "B": (*COMMON, 10131125)}
FULL = 2**24 - 1


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Audit:
    def __init__(self, arm, serial):
        self.cols = COLS[arm]
        self.serial = serial
        self.live = [FULL, FULL]
        self.record = [-1] * 12
        self.ended = False
        self.won = False
        self.spent = 0
        self.visits = []

    def apply(self, op, y, *, entropy=False):
        require(not self.ended, "action after report")
        if op == 12:
            require(y == -1 and not entropy, "invalid stop")
            self.ended = True
            return
        require(0 <= op < 12 and y in {0, 1}, "malformed reading")
        d, j = divmod(op, 6)
        require(not self.serial or d == int(self.live[0].bit_count() == 1), "premature switch")
        high = self.live[d] & self.cols[j]
        low = self.live[d] ^ high
        require(low and high and self.record[op] == -1, "uninformative or repeated purchase")
        if entropy:
            choices = []
            for k in range(2):
                if not self.serial or d == k:
                    bits = self.live[k]
                    n = bits.bit_count()
                    for a, c in enumerate(self.cols):
                        hits = (bits & c).bit_count()
                        choices.append((Fraction(min(hits, n - hits), n), -(6 * k + a)))
            require(op == -max(choices)[1], "entropy preference mismatch")
        self.live[d] = (low, high)[y]
        self.record[op] = y
        self.spent += 1
        self.visits.append(d)
        self.won = all(v.bit_count() == 1 for v in self.live)
        self.ended = self.won or self.spent == 9


def training(folder, report):
    with np.load(folder / "training.npz", allow_pickle=False) as f:
        log = f["stream"]
    require(log.shape == (report["steps"], 4) and log.dtype == np.int16, "training shape")
    total = wins = 0
    game = Audit("A", report["serial"])
    for op, y, reward, done in log.tolist():
        game.apply(op, y)
        require((reward, done) == (int(game.won), int(game.ended)), "training reward")
        if done:
            wins += reward
            total += 1
            game = Audit("A", report["serial"])
    require((total, wins) == (report["episodes"], report["successes"]), "training totals")
    return {
        "steps": len(log),
        "completed": total,
        "solved": wins,
        "unfinished_purchases": game.spent,
    }


def deployment(folder, report, arm, stage):
    scores = report["arms"][arm]
    claims = scores[stage]
    serial = report["serial"]
    expected = {"A": (390, 364), "B": (384, 360)}[arm][int(serial)]
    require(scores["optimal"] == expected, "unknown two-device reference")
    with np.load(folder / f"{arm}-{stage}.npz", allow_pickle=False) as f:
        actions = f["actions"]
        readings = f["readings"]
        spent = f["spent"]
        rewards = f["success"]
    require(actions.shape == (576, 9) and actions.dtype == np.int16, "action shape")
    require(readings.shape == (576, 2, 6) and readings.dtype == np.int8, "reading shape")
    require(spent.shape == rewards.shape == (576,) and rewards.dtype == bool, "score shape")
    states = {}
    solved = cost = interleaved = 0
    for index, trace in enumerate(actions.tolist()):
        pair = divmod(index, 24)
        g = Audit(arm, serial)
        for op in trace:
            if g.ended:
                require(op == -1, "extra action")
                continue
            key = tuple(g.record)
            require(states.setdefault(key, op) == op, "policy differs at identical input")
            require(0 <= op <= 12, "bad selection")
            d, j = divmod(op, 6)
            y = -1 if op == 12 else ((g.cols[j] >> pair[d]) & 1)
            g.apply(op, y, entropy=stage == "entropy")
        require(g.ended and g.record == readings[index].ravel().tolist(), "incomplete trace")
        require(g.won == rewards[index] and g.spent == spent[index], "score mismatch")
        solved += int(g.won)
        cost += g.spent
        interleaved += int(sum(x != y for x, y in zip(g.visits, g.visits[1:])) >= 2)
    require(claims == dict(cases=576, purchases=cost, solved=solved), "deployment totals")
    require(solved <= expected and (not serial or not interleaved), "constraint violation")
    return {**claims, "distinct_inputs": len(states), "revisited": interleaved}


def audit(folder):
    report = json.loads((folder / "summary.json").read_text())
    require(type(report["serial"]) is bool, "invalid rule")
    result = dict(seed=report["seed"], serial=report["serial"], training=training(folder, report))
    for arm in COLS:
        result[arm] = {
            stage: deployment(folder, report, arm, stage)
            for stage in ("initial", "entropy", "trained")
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    print(json.dumps([audit(path) for path in p.parse_args().runs], indent=2))
