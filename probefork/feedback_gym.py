"""Gymnasium adapter for one unknown instrument and an arm-aware reader."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .feedback import FeedbackEpisode, FeedbackObservation, ForecastInstrument, VIEWS, feedback_action
from .implicit_gym import _uniform, encode_counts
from .signal import Signal, SignalEpisode, SignalObservation, signal_action


class FeedbackEnv(gym.Env):
    """Use the same seed across views for paired tests of information access.

    Only the feedback channel changes. Every unused test stays legal, even
    a constant one. The controller gets no resolution signal before it
    submits or spends its entire budget.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, *, order=6, guarded=True, view="raw", grating=False, render_mode=None,
                 signal=None, family="routing"):
        model = ForecastInstrument(order, "left", guarded, family)
        self.family = family
        if view == "signal" and family != "routing":
            raise ValueError("noisy disclosure requires the routing family")
        if view not in (*VIEWS, "signal") or type(grating) is not bool or render_mode not in (None, "ansi"):
            raise ValueError("invalid feedback or rendering options")
        if signal is not None and (type(signal) is not Signal or view != "signal"):
            raise ValueError("signal requires view='signal' and an exact Signal specification")
        self.signal = Signal() if signal is None else signal
        self.order, self.guarded, self.view = order, guarded, view
        self.m, self.width = model.m, model.n.bit_length()
        self.grating, self.render_mode = grating, render_mode
        self.action_space = spaces.Discrete(self.m + 1)
        self.observation_space = spaces.Dict(
            {
                "history": spaces.Box(-1, self.m - 1, (order + 1, 2), dtype=np.int32),
                "remaining": spaces.Box(0, order + 1, (1,), dtype=np.int32),
                "counts": spaces.MultiBinary((self.m, 2, self.width)),
                "arm": spaces.Discrete(3),
            }
        )
        if self.view == "mask":
            self.observation_space["informative"] = spaces.MultiBinary(self.m)
        if self.view == "signal":
            self.observation_space["message"] = spaces.Box(
                low=np.array([-1, -1], np.int32), high=np.array([self.m - 1, 1], np.int32),
                dtype=np.int32,
            )
        self._episode = None
        self._done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        arm = ("left", "right")[int(self.np_random.integers(2))]
        model = ForecastInstrument(self.order, arm, self.guarded, self.family)
        name = model.unrank(_uniform(self.np_random, model.n))
        # Keep the random stream aligned across views even without reseeding.
        coin = int.from_bytes(self.np_random.bytes(16), "little")
        if self.view == "signal":
            self._episode = SignalEpisode(
                model, name, signal=self.signal, seed=coin, grating=self.grating
            )
        else:
            self._episode = FeedbackEpisode(model, name, view=self.view, grating=self.grating)
        self._done = False
        return self._output(), {}

    def _output(self):
        obs = self._episode.observe()
        past = np.full((self.order + 1, 2), -1, dtype=np.int32)
        if obs.history:
            past[:len(obs.history)] = obs.history
        values = np.zeros((self.m, 2, self.width), dtype=np.int8)
        if not self._done and self.view != "signal":
            for j, a, b in obs.counts:
                values[j] = encode_counts((a, b), self.width)
        result = dict(
            history=past,
            remaining=np.array([obs.remaining], dtype=np.int32),
            counts=values,
            arm=(None, "left", "right").index(obs.arm) if self.view == "known" else 0,
        )
        if self.view == "mask":
            result["informative"] = np.array(
                [not self._done and j in obs.informative for j in range(self.m)], dtype=np.int8
            )
        if self.view == "signal":
            pair = obs.question, obs.answer
            result["message"] = np.array(
                [v if v is not None and not self._done else -1 for v in pair], np.int32
            )
        return result

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset is required")
        used = {j for j, _ in self._episode.observe().history}
        return np.array([j not in used for j in range(self.m + 1)], dtype=bool)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        try:
            a = np.asarray(action)
            legal = (
                a.dtype.kind in "iu" and a.shape == () and 0 <= int(a) <= self.m
                and self.action_masks()[int(a)]
            )
        except (TypeError, ValueError, OverflowError):
            legal = False
        if not legal:
            self._done = True
            return self._output(), -1.0, True, False, dict(valid=False, status="illegal")
        result = self._episode.step(None if int(a) == self.m else int(a))
        if result is None:
            return self._output(), 0.0, False, False, {}
        self._done = True
        proof, score = result
        return self._output(), float(score.reward), True, False, dict(
            valid=score.valid, status=proof.verdict, spent=score.spent,
        )

    def render(self):
        if self.render_mode is None:
            return None
        if self._episode is None:
            return "Reset to begin."
        obs = self._episode.observe()
        return f"Readings {obs.history}. {obs.remaining} purchases remaining."


def optimal_action(observation, *, signal=Signal(), family="routing"):
    """Use the public observation and known family and signal parameters."""
    h = observation["history"]
    counts = observation["counts"]
    order, m = len(h) - 1, len(counts)
    guarded = m == order + 4
    if m != ForecastInstrument(order, "left", guarded, family).m:
        raise ValueError("unexpected width")
    history = tuple((int(j), int(bit)) for j, bit in h if j >= 0)
    if int(observation["remaining"][0]) != order + 1 - len(history):
        raise ValueError("wrong horizon")
    if "message" in observation:
        ask, bit = (None if v == -1 else int(v) for v in observation["message"])
        obs = SignalObservation(order, guarded, signal, history, ask, bit)
        choice = signal_action(obs)
        return m if choice is None else choice
    arm = (None, "left", "right")[int(observation["arm"])]

    def decode(bits):
        return sum(int(v) << i for i, v in enumerate(bits))

    signals = tuple((j, decode(a), decode(b)) for j, (a, b) in enumerate(counts) if a.any() or b.any())
    mask = tuple(map(int, np.flatnonzero(observation.get("informative", ()))))
    view = "mask" if "informative" in observation else "known" if arm else "counts" if signals else "raw"
    obs = FeedbackObservation(order, guarded, view, history, signals, arm, family, mask)
    j = feedback_action(obs)
    return j if j is not None else m
