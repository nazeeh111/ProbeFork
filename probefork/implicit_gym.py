"""Gymnasium task with conditional counts as the only look at the public model."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .implicit import Implicit, ImplicitEpisode
from .mixture import Mixture


def encode_counts(values, width):
    """Standard binary encoding, least significant bit first. No float rounding."""
    return np.array([[(v >> i) & 1 for i in range(width)] for v in values], dtype=np.int8)


def _uniform(generator, upper):
    """Rejection sampling also supports candidate counts above int64."""
    width = (upper - 1).bit_length()
    while True:
        value = int.from_bytes(generator.bytes((width + 7) // 8), "little") & ((1 << width) - 1)
        if value < upper:
            return value


class CountsEnv(gym.Env):
    """One measurement per step or submit with the exact symbolic verifier.

    Only the remaining budget, acquired bits and candidate counts for each
    potential next answer are visible. The instrument label, candidate name
    and the other instrument's predictions never enter the observation.
    Set family='mixture' for the threshold construction. Its optional
    threshold and compact parameters are fixed across episodes.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self, *, order=3, arm="random", budget=None, shuffle=False, grating=False,
        render_mode=None, family="high-starts", threshold=None, compact=False
    ):
        if family not in ("high-starts", "mixture") or type(compact) is not bool:
            raise ValueError("unknown family or invalid compact flag")
        if family != "mixture" and (threshold is not None or compact):
            raise ValueError("threshold and compact require family='mixture'")
        self.family = family
        self._kwargs = dict(threshold=threshold, compact=compact) if family == "mixture" else {}
        self._instrument = Mixture if family == "mixture" else Implicit
        preview = self._instrument(order, "left", **self._kwargs)
        if arm not in ("random", "left", "right", "base"):
            raise ValueError("unknown arm")
        if type(shuffle) is not bool or type(grating) is not bool:
            raise ValueError("shuffle and grating must be bool")
        if render_mode not in (None, "ansi"):
            raise ValueError("unknown render mode")
        self.order, self.arm, self.render_mode = order, arm, render_mode
        self.shuffle, self.grating = shuffle, grating
        self.m = preview.m - int(arm == "base")
        self.width = preview.m + 1
        self.budget = order + 1 if budget is None else budget
        if type(self.budget) is not int or not 1 <= self.budget <= self.m:
            raise ValueError("budget must be between one and the menu width")
        self.action_space = spaces.Discrete(self.m + 1)
        self.observation_space = spaces.Dict(
            {
                "counts": spaces.MultiBinary((self.m, 2, self.width)),
                "survivors": spaces.MultiBinary(self.width),
                "readings": spaces.Box(-1, 1, shape=(self.m,), dtype=np.int8),
                "remaining": spaces.Box(0, self.budget, shape=(1,), dtype=np.int32),
            }
        )
        self._done = True
        self._episode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Consume exactly one orientation draw even for a fixed arm, so the
        # same seed keeps the case and presentation aligned in paired runs.
        flag = int(self.np_random.integers(2))
        arm = ("left", "right")[flag] if self.arm == "random" else self.arm
        model = self._instrument(self.order, arm, **self._kwargs)
        name = model.unrank(_uniform(self.np_random, model.n))
        self._order = (
            tuple(map(int, self.np_random.permutation(self.m)))
            if self.shuffle
            else tuple(range(self.m))
        )
        self._flips = (
            tuple(map(int, self.np_random.integers(2, size=self.m)))
            if self.shuffle
            else (0,) * self.m
        )
        self._episode = ImplicitEpisode(model, name, self.budget, grating=self.grating)
        self._done = False
        return self._output(), {}

    def _output(self):
        obs = self._episode.observe()
        test = dict(obs.history)
        offered = obs.instrument.branches(obs.history)
        sizes = []
        measured = np.full(self.m, -1, dtype=np.int8)
        for i, (j, flip) in enumerate(zip(self._order, self._flips, strict=True)):
            if j in test:
                measured[i] = test[j] ^ flip
                sizes.extend((0, 0))
            else:
                sizes.extend(offered[j][::-1] if flip else offered[j])
        n = obs.instrument.count(obs.history)
        return dict(
            counts=encode_counts(sizes, self.width).reshape(self.m, 2, self.width),
            survivors=encode_counts([n], self.width)[0],
            readings=measured,
            remaining=np.array([obs.remaining], dtype=np.int32),
        )

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset is required")
        choices = self._episode.observe().available
        return np.asarray([j in choices for j in self._order] + [True], dtype=bool)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        try:
            raw = np.asarray(action)
            legal = (
                raw.dtype.kind in "iu"
                and raw.shape == ()
                and 0 <= int(raw) <= self.m
                and self.action_masks()[int(raw)]
            )
        except (ValueError, TypeError, OverflowError):
            legal = False
        if not legal:
            self._done = True
            return self._output(), -1.0, True, False, dict(valid=False, status="illegal")
        if int(raw) != self.m:
            obs = self._episode.measure(self._order[int(raw)])
            if obs.remaining and any(
                a and b for a, b in obs.instrument.branches(obs.history).values()
            ):
                return self._output(), 0.0, False, False, {}
        obs = self._episode.observe()
        report = obs.instrument.prove(obs.history)
        score = self._episode.submit(report)
        self._done = True
        return (
            self._output(),
            float(score.reward),
            True,
            False,
            dict(
                valid=score.valid,
                status=report.verdict,
                spent=score.spent,
                unjustified=score.unjustified,
            ),
        )

    def render(self):
        if self.render_mode is None:
            return None
        if self._episode is None:
            return "Reset to begin."
        obs = self._episode.observe()
        return f"{obs.instrument.count(obs.history)} candidates, {obs.remaining} readings left."
