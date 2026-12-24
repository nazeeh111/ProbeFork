"""Black-box checks of the packaged implementation against completed direct runs."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from functools import cache
import sys
from unittest.mock import patch

from probefork import (
    ForecastInstrument, Signal, SignalEpisode, SignalObservation, SignalOracle,
    Table, signal_action, signal_curve, signal_value,
)
from probefork.core import prove, verify
from probefork.realize import seed
from probefork.signal import question

from .direct import require


def probabilities(signal, bit):
    x = signal.strength
    if signal.channel == "erase":
        return {bit: x, None: 1 - x}
    return {bit: (1 + x) / 2, 1 - bit: (1 - x) / 2}


def check_sampler(signal):
    """Enumerate the integer draw, then restore the real RNG for episode trials."""
    class Ticket:
        def __init__(self, index):
            self.index = index

        def randrange(self, n):
            sizes.append(n)
            return self.index

    with patch("probefork.signal.Random", Ticket):
        for bit in (0, 1):
            sizes = []
            counts = Counter([signal.draw(bit, 0)])
            n, = sizes
            counts.update(signal.draw(bit, i) for i in range(1, n))
            require(sizes == [n] * n, "unexpected sampling space")
            require(counts == Counter({z: p*n for z, p in probabilities(signal, bit).items()}),
                    (signal, bit, counts))


@cache
def trial_seed(signal, bit, answer):
    if bit is None:
        return 0
    for index in range(100_000):
        if signal.draw(bit, index) == answer:
            return index
    raise AssertionError((signal, bit, answer, "unreachable output"))


def reject(fn, *args, exception=ValueError):
    try:
        fn(*args)
    except exception:
        return
    raise AssertionError((fn, args, "unexpectedly accepted input"))


def invalid_inputs():
    for args in ((True,), (0.25,), (Q(-1, 4),), (2,), (1, "unknown")):
        reject(Signal, *args)
    reject(Signal().draw, True)
    reject(SignalOracle, Table(3, (1, 2)), Table(3, (1, 5)), 2)
    reject(SignalOracle, Table(2, (0,)), Table(2, (0,)), 1)
    a, b = seed("ratio")
    reject(SignalOracle, a, b, 0)
    oracle = SignalOracle(a, b, 3)
    reject(oracle.choose, (), Signal(), 1)
    reject(oracle.question, ((0, 0), (0, 0)))
    reject(oracle.question, ((0, 0), (1, 0), (2, 0)))
    reject(oracle.question, ((True, 0),))
    reject(oracle.question, ((0, 2),))
    # After reading c,e on the unguarded order-three core the last test
    # depends on a real, public question about test x.
    hist = ((0, 0), (1, 0), (4, 0))
    o = SignalObservation(3, False, Signal(1), hist, 2, 1)
    require(signal_action(o) == 2, "wrong core action")
    for bad in (replace(o, answer=None), replace(o, answer=True), replace(o, question=3),
                replace(o, question=2.0), replace(o, history=()), replace(o, history=hist + ((0, 0),)),
                replace(o, history=hist + ((2, 1),)), replace(o, signal=None)):
        reject(signal_action, bad)
    for k in (6, 7, 8):
        for q, a in ((None, 1), (0, None), (0, 0)):
            reject(signal_action, SignalObservation(k, True, Signal(), (), q, a))


class Replay:
    """Walk every public policy branch, carrying the actual paper rows in both arms."""

    def __init__(self, table, totals):
        self.table = table
        self.totals = totals
        self.k = table.order
        self.guarded = table.name.startswith("guard")
        self.checked = set()
        self.questions = {}
        self.oracle = None
        if self.k == 2:
            self.models = seed("ratio" if table.size == 30 else "different-starts")
            self.oracle = SignalOracle(*self.models, 3)
            for model, words in zip(self.models, table.arms, strict=True):
                rows = tuple(sum(b << j for j, b in enumerate(row)) for row in model.rows())
                require(rows == words, (table.name, "seed masks"))
        else:
            self.models = tuple(ForecastInstrument(self.k, arm, self.guarded)
                                for arm in ("left", "right"))
            for model, words in zip(self.models, table.arms, strict=True):
                require(model.n == table.size and model.m == table.width, "instrument dimensions")
                require(tuple(model.word(w) for w in table.arms[0]) == words, "word mismatch")

    def ask(self, history, groups):
        if history in self.questions:
            return self.questions[history]
        used = {j for j, _ in history}
        sets = []
        for arm, ids in enumerate(groups):
            words = self.table.arms[arm]
            productive = set()
            if len(ids) > 1:
                for j in range(self.table.width):
                    if j not in used:
                        ones = sum(words[i] >> j & 1 for i in ids)
                        if 1 in (ones, len(ids) - ones):
                            productive.add(j)
            sets.append(productive)
        wanted = None if sets[0] & sets[1] else min(sets[0] or sets[1], default=None)
        actual = (self.oracle.question(history) if self.oracle else
                  question(self.k, self.guarded, history))
        require(actual == wanted, (history, wanted, actual))
        bits = tuple(int(wanted in s) for s in sets) if wanted is not None else (None, None)
        self.questions[history] = wanted, bits
        return wanted, bits

    def action(self, history, q, answer):
        if self.oracle:
            move = self.oracle.choose(history, self.signal, answer)
        else:
            obs = SignalObservation(self.k, self.guarded, self.signal, history, q, answer)
            move = signal_action(obs)
        if move is not None:
            require(type(move) is int and 0 <= move < self.table.width and
                    move not in dict(history), (history, move))
        return move

    def report(self, arm, history, ids):
        key = arm, history
        if key in self.checked:
            return
        self.checked.add(key)
        model = self.models[arm]
        budget = self.k + 1
        verdict = "identified" if len(ids) == 1 else "unresolved"
        # A surviving name is insufficient evidence in an unresolved group.
        # For a genuine singleton submit a different, otherwise valid name.
        wrong = ids[0] if len(ids) > 1 else (ids[0] + 1) % self.table.size
        if self.oracle:
            proof = prove(model, history)
            require(proof.candidates == ids and proof.verdict == verdict, (history, proof))
            witnesses = ids
            bad = replace(proof, verdict="identified", candidates=(wrong,), separator=None)
            require(verify(model, history, proof, budget=budget), "valid report rejected")
            require(not verify(model, history, bad, budget=budget), "forgery accepted")
            require(not verify(model, history, proof, budget=len(history)-1), "overspend accepted")
        else:
            proof = model.prove(history)
            names = {self.table.arms[0][i] for i in ids}
            require(proof.size == len(ids) and proof.verdict == verdict, (history, proof))
            require(set(proof.witnesses) <= names, (history, proof, names))
            witnesses = tuple(i for i in ids if self.table.arms[0][i] in proof.witnesses)
            require(len(witnesses) == len(proof.witnesses) == min(len(ids), 2),
                    "wrong witness count")
            require(proof.mask == sum(1 << j for j, b in history)
                    and proof.bits == sum(b << j for j, b in history), "nonphysical evidence")
            bad = replace(proof, size=1, witnesses=(self.table.arms[0][wrong],),
                          verdict="identified", separator=None)
            require(model.verify(history, proof, budget=budget), "valid report rejected")
            require(not model.verify(history, bad, budget=budget), "forgery accepted")
            require(not model.verify(history, proof, budget=len(history)-1), "overspend accepted")
        if verdict == "unresolved":
            j = proof.separator
            require(type(j) is int and 0 <= j < self.table.width and j not in dict(history),
                    "bad separator")
            require({self.table.arms[arm][i] >> j & 1 for i in witnesses} == {0, 1},
                    "witnesses agree on separator")
        else:
            require(proof.separator is None, "separator on a singleton")
        self.totals["distinct_reports"] += 1

    def trial(self, arm, history, ids, event):
        """One actual seeded episode per observed arm, symbol, truth and verdict category."""
        q, bit, answer = event
        category = (arm, bit, answer, len(ids) == 1, len(history) == self.k + 1)
        if category in self.trials:
            return
        self.trials.add(category)
        model = self.models[arm]
        ep = SignalEpisode(model, self.table.arms[0][ids[0]], signal=self.signal,
                           seed=trial_seed(self.signal, bit, answer))
        for step in range(len(history) + 1):
            obs = ep.observe()
            require(obs.history == history[:step] and obs == ep.observe(), "unstable observation")
            expected = (q, answer) if step == self.k else (None, None)
            require((obs.question, obs.answer) == expected, (obs, expected))
            move = history[step][0] if step < len(history) else None
            require(signal_action(obs) == move, (obs, move))
            result = ep.step(move)
            if result is not None:
                break
        proof, score = result
        require(ep.observe().history == history, "different purchased readings")
        require(model.verify(history, proof, budget=self.k + 1), "bad episode proof")
        require(score.valid and score.reward == int(len(ids) == 1)
                and score.spent == len(history), score)
        reject(ep.step, None, exception=RuntimeError)
        self.totals["seeded_episodes"] += 1

    def finish(self, arm, history, ids, probability, event):
        self.report(arm, history, ids)
        if not self.oracle:
            self.trial(arm, history, ids, event)
        self.successes += probability * int(len(ids) == 1)
        self.purchases += probability * len(ids) * len(history)
        self.mass[arm] += probability * len(ids)
        self.totals["weighted_leaves"] += 1

    def visit(self, history, groups):
        require(len(groups[0]) == len(groups[1]) > 0, "pre-signal support")
        last = len(history) == self.k
        q, bits = self.ask(history, groups) if last else (None, (None, None))
        laws = [probabilities(self.signal, b) if q is not None else {None: 1} for b in bits]
        for answer in (None, 0, 1):
            p = [law.get(answer, 0) for law in laws]
            if not any(p):
                continue
            move = self.action(history, q, answer)
            if move is None:
                for arm, weight in enumerate(p):
                    if weight:
                        self.finish(arm, history, groups[arm], weight, (q, bits[arm], answer))
                continue
            for y in (0, 1):
                path = history + ((move, y),)
                parts = tuple(tuple(i for i in ids if (words[i] >> move & 1) == y)
                              for words, ids in zip(self.table.arms, groups, strict=True))
                if not last and any(parts):
                    self.visit(path, parts)
                if last:
                    for arm, weight in enumerate(p):
                        if parts[arm] and weight:
                            self.finish(arm, path, parts[arm], weight, (q, bits[arm], answer))

    def run(self, signal):
        self.signal = signal
        self.trials = set()
        self.successes = self.purchases = 0
        self.mass = [0, 0]
        self.visit((), (range(self.table.size),) * 2)
        require(self.mass == [self.table.size] * 2, "lost probability mass")
        self.totals["policy_values"] += 1
        self.totals["arm_name_pairs"] += 2 * self.table.size
        return self.successes, self.purchases


def compare(results):
    invalid_inputs()
    totals, sampled = Counter(), set()
    for audit in results:
        table = audit.table
        print(f"Comparing {table.name}", file=sys.stderr, flush=True)
        replay = Replay(table, totals)
        explicit = None
        if table.order == 7:
            explicit = SignalOracle(*(m.explicit() for m in replay.models), 8)
        curve = replay.oracle.curve() if replay.oracle else signal_curve(
            table.order, guarded=replay.guarded)
        if explicit:
            require(explicit.curve() == curve, "order-seven unrestricted envelope")
        expected = [(lo, hi, line.count, line.gain) for lo, hi, line in audit.pieces["flip"]]
        require([(s.start, s.stop, s.raw, s.gain) for s in curve] == expected, table.name)
        for index, (key, expected_value) in enumerate(audit.fixed.items(), 1):
            channel, x = key
            signal = Signal(x, channel)
            if signal not in sampled:
                check_sampler(signal)
                sampled.add(signal)
            if explicit:
                unrestricted = explicit.value(signal)
                require((unrestricted.solved, unrestricted.purchases) == audit.values[key],
                        (table.name, key, unrestricted, audit.values[key]))
                totals["order7_unrestricted_values"] += 1
            value = (replay.oracle.value(signal) if replay.oracle else
                     signal_value(table.order, signal, guarded=replay.guarded))
            require((value.solved, value.purchases) == expected_value,
                    (table.name, key, value, expected_value))
            actual = replay.run(signal)
            require(actual == expected_value, (table.name, key, actual, expected_value))
            if explicit and index % 8 == 0:
                print(f"{table.name} checked {index}/{len(audit.fixed)} values",
                      file=sys.stderr, flush=True)
    totals["sample_laws"] = 2 * len(sampled)
    return totals
