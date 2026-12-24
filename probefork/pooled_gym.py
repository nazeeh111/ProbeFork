"""Gymnasium selection task with independent devices and a shared deadline."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .core import Panel
from .pooled import PooledEpisode, PooledObservation
from .realize import construction, realize


def encode(observation: PooledObservation) -> dict[str, np.ndarray]:
    """Expose a shared prediction table and one separate record per device."""
    t = observation.table
    grid = np.full((len(observation.histories), t.m), -1, dtype=np.int8)
    for k, history in enumerate(observation.histories):
        for j, answer in history:
            grid[k, j] = answer
    return {
        "predictions": np.asarray(t.rows(), dtype=np.int8),
        "readings": grid,
        "remaining": np.asarray([observation.remaining], dtype=np.int32),
    }


def legal(observation: PooledObservation, *, serial=False, informative=False):
    """Mask from public information alone. The final operation submits the evidence."""
    t = observation.table
    n = len(observation.histories)
    result = np.zeros(n * t.m + 1, dtype=bool)
    result[-1] = True
    if observation.remaining:
        for device, (live, record) in enumerate(
            zip(observation.live, observation.histories, strict=True)
        ):
            split = t.splitters(live)
            if serial and not split:
                continue
            start = device * t.m
            if informative:
                for j in split:
                    result[start + j] = True
            else:
                result[start : start + t.m] = True
                for j, _ in record:
                    result[start + j] = False
            if serial:
                break
    return result


class PooledEnv(gym.Env):
    """One action buys one reading on one device or calls the exact reader.

    Each episode selects one public menu. Truths are independent uniform
    draws with replacement. In serial mode finish in increasing device order.
    The optional informative filter is determined by the public table alone.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self,
        *,
        pool=None,
        copies=2,
        budget=9,
        serial=False,
        informative=False,
        render_mode=None,
    ):
        super().__init__()
        if type(copies) is not int or copies < 1:
            raise ValueError("use a positive integer number of copies")
        if type(budget) is not int or not 0 <= budget <= np.iinfo(np.int32).max:
            raise ValueError("use a nonnegative int32 budget")
        if type(serial) is not bool or type(informative) is not bool:
            raise ValueError("serial and informative must be booleans")
        if render_mode not in {None, "ansi"}:
            raise ValueError("expected render_mode='ansi' or None")
        if pool is None:
            family = realize(construction("pooled"))
            pool = (family.left, family.right)
        self.pool = tuple(pool)
        if not self.pool or any(not isinstance(p, Panel) for p in self.pool):
            raise ValueError("expected a nonempty pool of executable panels")
        shapes = {(t.n, t.m) for t in (panel.compile() for panel in self.pool)}
        if len(shapes) != 1:
            raise ValueError("all panels must have the same shape")
        self.n, self.m = shapes.pop()
        if not self.m:
            raise ValueError("supply at least one test")
        self.copies, self.budget = copies, budget
        self.serial, self.informative = serial, informative
        self.render_mode = render_mode
        self.submit = copies * self.m
        self.action_space = spaces.Discrete(self.submit + 1)
        self.observation_space = spaces.Dict(
            {
                "predictions": spaces.MultiBinary((self.n, self.m)),
                "readings": spaces.Box(-1, 1, (copies, self.m), dtype=np.int8),
                "remaining": spaces.Box(0, budget, (1,), dtype=np.int32),
            }
        )
        self._episode: PooledEpisode | None = None
        self._done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        panel = self.pool[int(self.np_random.integers(len(self.pool)))]
        rows = tuple(map(int, self.np_random.integers(self.n, size=self.copies)))
        self._episode = PooledEpisode(panel, rows, self.budget)
        self._done = False
        return encode(self.observe()), {}

    def observe(self) -> PooledObservation:
        """Public equivalent for an exact solver or a custom observation wrapper."""
        if self._episode is None:
            raise RuntimeError("reset before observing")
        return self._episode.observe()

    def action_masks(self):
        if self._done:
            raise RuntimeError("reset is required")
        return legal(self.observe(), serial=self.serial, informative=self.informative)

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        try:
            x = np.asarray(action)
        except (TypeError, ValueError, OverflowError):
            x = None
        if (
            x is None
            or x.dtype.kind not in "iu"
            or x.shape != ()
            or not self.action_space.contains(x)
            or not self.action_masks()[int(x)]
        ):
            self._done = True
            obs = self.observe()
            info = {"valid": False, "status": "illegal", "spent": self.budget - obs.remaining}
            return encode(obs), -1.0, True, False, info
        op = int(x)
        if op == self.submit:
            obs = self.observe()
        else:
            obs = self._episode.measure(*divmod(op, self.m))
            if obs.remaining and any(obs.table.splitters(s) for s in obs.live):
                return encode(obs), 0.0, False, False, {}
        self._done = True
        reports = obs.reports()
        grade = self._episode.submit(reports)
        info = {
            "status": "certified" if grade.reward == 1 else "unresolved",
            "valid": grade.valid,
            "verdicts": tuple(r.verdict for r in reports),
            "spent": grade.spent,
        }
        return encode(obs), float(grade.reward), True, False, info

    def render(self):
        if self.render_mode == "ansi":
            obs = self.observe()
            return f"{obs.remaining} left | records {obs.histories} | possible {tuple(map(int.bit_count, obs.live))}"
        return None
