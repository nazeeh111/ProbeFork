"""Repeated raw calibration followed by one test of diagnostic performance."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .calibration import CalibrationEpisode, CalibrationObservation, optimal_calibration_policy
from .implicit import Implicit, start_counts
from .implicit_gym import _uniform


class CalibrationEnv(gym.Env):
    """Hide a fixed arm throughout a sequence of independent specimens.

    Observations are padded, ordered (test, answer) histories. Neither
    conditional counts nor automatic stops on resolution enter this task.
    A special final action advances to the next specimen or submits the
    final experiment to an exact, arm-aware reader.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, *, order=3, budget=5, trials=2, grating=False, render_mode=None):
        cfg = start_counts(order)
        self.m = cfg["tests"]
        if type(budget) is not int or not 0 <= budget <= self.m:
            raise ValueError("invalid calibration budget")
        if type(trials) is not int or trials < 0:
            raise ValueError("invalid number of trials")
        if type(grating) is not bool or render_mode not in (None, "ansi"):
            raise ValueError("invalid rendering options")
        self.order, self.budget, self.trials = order, budget, trials
        self.grating, self.render_mode = grating, render_mode
        self.action_space = spaces.Discrete(self.m + 1)
        self.observation_space = spaces.Dict(
            {
                "histories": spaces.Box(-1, self.m - 1, (trials + 1, self.m, 2), dtype=np.int32),
                "stage": spaces.Discrete(trials + 1),
                "remaining": spaces.Box(0, self.m, (1,), dtype=np.int32),
            }
        )
        self._done = True
        self._episode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        arm = ("left", "right")[int(self.np_random.integers(2))]
        device = Implicit(self.order, arm)
        names = tuple(
            device.unrank(_uniform(self.np_random, device.n)) for _ in range(self.trials + 1)
        )
        self._episode = CalibrationEpisode(device, names, self.budget, grating=self.grating)
        self._done = False
        return self._output(), {}

    def _output(self):
        obs = self._episode.observe()
        histories = np.full((self.trials + 1, self.m, 2), -1, dtype=np.int32)
        for i, history in enumerate(obs.histories):
            if history:
                histories[i, : len(history)] = history
        return dict(
            histories=histories,
            stage=len(obs.histories) - 1,
            remaining=np.array([obs.remaining], np.int32),
        )

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset is required")
        available = self._episode.observe().available
        return np.array([j in available for j in range(self.m)] + [True], dtype=bool)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        try:
            a = np.asarray(action)
            valid = (
                a.dtype.kind in "iu"
                and a.shape == ()
                and 0 <= int(a) <= self.m
                and self.action_masks()[int(a)]
            )
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            self._done = True
            return self._output(), -1.0, True, False, dict(status="illegal", valid=False)
        result = self._episode.step(None if int(a) == self.m else int(a))
        if result is None:
            return self._output(), 0.0, False, False, {}
        self._done = True
        report, score = result
        info = dict(
            valid=score.valid,
            status=report.verdict,
            target_tests=score.spent,
            calibration_tests=sum(map(len, self._episode.observe().histories[:-1])),
        )
        return self._output(), float(score.reward), True, False, info

    def render(self):
        if self.render_mode is None:
            return None
        if self._episode is None:
            return "Reset to begin."
        obs = self._episode.observe()
        specimen = "Target" if obs.target else f"Calibration specimen {len(obs.histories)}"
        return f"{specimen}, {obs.remaining} readings left."


def optimal_action(observation, *, budget=5):
    """Reference controller. Pass the public per-specimen calibration budget."""
    tensor = observation["histories"]
    trials, m = tensor.shape[0] - 1, tensor.shape[1]
    stage = int(observation["stage"])
    histories = tuple(
        tuple((int(j), int(y)) for j, y in row if j != -1) for row in tensor[: stage + 1]
    )
    obs = CalibrationObservation(m - 4, budget, trials, histories)
    if obs.remaining != int(observation["remaining"][0]):
        raise ValueError("inconsistent stage or calibration budget")
    action = optimal_calibration_policy(obs)
    return m if action is None else action
