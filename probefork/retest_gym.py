"""Gymnasium view of the same-specimen sensor experiment."""

from dataclasses import replace
from random import Random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .retest import RetestEpisode, RetestView

VERDICTS = ("A", "B", "equivalent", "unresolved", "no-proof")


def observation(data):
    """Recover the public problem and ordered transcript only."""
    design = ("depth", "flags")[int(data["design"])]
    k = int(data["order"][0])
    sequence = tuple((int(j), int(y)) for j, y in data["history"] if j >= 0)
    return RetestView(k, len(data["history"]), bool(data["redraw"]), sequence, design)


class RetestEnv(gym.Env):
    """Purchase a test or report the arrangement, equal laws or uncertainty.

    With redraw=None both capabilities are sampled equally and disclosed.
    Setting the same seed in the two modes pairs their private draws.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, *, order=4, budget=8, redraw=True, track="select", device=None,
                 render_mode=None, design="depth"):
        super().__init__()
        challenge = RetestView(order, budget, design=design).challenge
        self.names, self.design = challenge.names, design
        if (type(budget) is not int or budget < 1 or not (redraw is None or type(redraw) is bool)
                or track not in ("select", "verdict") or render_mode not in (None, "ansi")
                or device not in (None, "circuit", "grating")
                or (device is not None and self.names > 512)):
            raise ValueError("invalid retest experiment")
        self.order, self.budget, self.redraw = order, budget, redraw
        self.device, self.track, self.render_mode = device, track, render_mode
        self.width = challenge.width
        if self.width > 1 << 20:
            raise ValueError("use RetestEpisode for very wide action spaces")
        self.action_space = spaces.Discrete(self.width+(1 if track == "select" else len(VERDICTS)))
        self.observation_space = spaces.Dict({
            "history": spaces.Box(-1, self.width-1, (budget, 2), dtype=np.int32),
            "available": spaces.MultiBinary(self.width),
            "redraw": spaces.Discrete(2),
            "design": spaces.Discrete(2),
            "order": spaces.Box(2, self.width, (1,), dtype=np.int32),
        })
        self._trial, self._done = None, True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = Random(int(self.np_random.integers(2**63-1)))
        arm = rng.choice(("A", "B"))
        row = rng.randrange(self.names)
        settings = tuple(rng.randrange(2) for _ in range(self.budget))
        redraw = rng.choice((True, False)) if self.redraw is None else self.redraw
        self._trial = RetestEpisode(self.order, self.budget, arm, row, settings,
                                    redraw=redraw, device=self.device, design=self.design)
        self._done = False
        return self._obs(), {}

    def _obs(self):
        view = self._trial.observe()
        history = np.full((self.budget, 2), -1, dtype=np.int32)
        if view.history:
            history[:len(view.history)] = view.history
        available = np.zeros(self.width, dtype=np.int8)
        if not self._done:
            available[list(view.available)] = 1
        return dict(history=history, available=available, redraw=int(view.redraw),
                    design=int(self.design == "flags"), order=np.array([self.order], np.int32))

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset required")
        mask = np.ones(self.action_space.n, dtype=bool)
        mask[:self.width] = self._obs()["available"]
        return mask

    def _finish(self, claim):
        result = self._trial.submit(claim)
        self._done = True
        verdict = claim.verdict if result.valid else None
        info = dict(valid=result.valid, spent=result.spent, unjustified=result.unjustified,
                    identified=verdict in ("A", "B"), equivalent=verdict == "equivalent",
                    no_proof=verdict == "no-proof")
        return self._obs(), float(result.reward), True, False, info

    def step(self, action):
        if self._done:
            raise RuntimeError("reset required")
        if np.ma.isMaskedArray(action):
            return self._finish(None)
        try:
            action = np.asarray(action)
        except (ValueError, TypeError, OverflowError):
            return self._finish(None)
        if action.dtype.kind not in "iu" or not self.action_space.contains(action):
            return self._finish(None)
        j = int(action)
        view = self._trial.observe()
        if j < self.width:
            if j not in view.available:
                return self._finish(None)
            view = self._trial.measure(j)
            if self.track == "select" and not view.available:
                return self._finish(view.prove())
            return self._obs(), 0., False, False, {}
        report = view.prove()
        if self.track == "verdict":
            report = replace(report, verdict=VERDICTS[j-self.width])
        return self._finish(report)

    def render(self):
        if self.render_mode != "ansi" or self._trial is None:
            return None
        view = self._trial.observe()
        return f"redraw={view.redraw} | sensor {view.e} | readings {view.history}"
