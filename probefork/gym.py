"""Gymnasium and Stable-Baselines3 entry points.

Import this module to register the three reporting views, a one-error
variant, shared budgets, compressed forecasts and hidden instruments. The structured
view requires the full evidence set. The verdict view supplies bookkeeping,
and the selection view isolates experimental decisions from interpretation.
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .core import Episode, Report, indices, prove
from .generate import draw, generate
from .fault import FaultEpisode, prove_one


class ProbeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self,
        *,
        domain="circuit",
        mode="train",
        n=16,
        m=6,
        budget=3,
        arm="random",
        track="verdict",
        render_mode=None,
        pool=None,
        one_error=False,
    ):
        super().__init__()
        if track not in {"verdict", "select", "submit"}:
            raise ValueError("bad reporting track")
        if arm not in {"base", "left", "right", "control", "random", "ordinary"}:
            raise ValueError("unknown menu")
        if render_mode not in {None, "ansi"} or type(budget) is not int or budget < 1:
            raise ValueError("invalid render mode or budget")
        if type(one_error) is not bool:
            raise ValueError("one_error must be a boolean")
        self.one_error = one_error
        self._interpreter = prove_one if one_error else prove
        self.opts = dict(domain=domain, mode=mode, n=n, m=m)
        self.render_mode = render_mode
        self.track, self.arm = track, arm
        self.n, self.m, self.budget = n, m + int(arm != "base"), budget
        self.pool = tuple(pool) if pool is not None else ()
        self.observation_space = spaces.Dict(
            {
                "predictions": spaces.MultiBinary((self.n, self.m)),
                "readings": spaces.Box(-1, 1, (self.m,), dtype=np.int8),
                "remaining": spaces.Box(0, budget, (1,), dtype=np.int32),
            }
        )
        if track == "submit":
            self.action_space = spaces.MultiDiscrete([self.m + 3] + [2] * n + [self.m + 1])
        else:
            self.action_space = spaces.Discrete(self.m + 3 * int(track == "verdict"))
        self._done = True

    def _output(self):
        obs = self._episode.observe()
        tested = np.full(self.m, -1, dtype=np.int8)
        for j, y in obs.history:
            tested[j] = y
        return {
            "predictions": np.asarray(obs.table.rows(), dtype=np.int8),
            "readings": tested,
            "remaining": np.asarray([obs.remaining], dtype=np.int32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.pool:
            panel = self.pool[int(self.np_random.integers(len(self.pool)))]
        else:
            key = int(self.np_random.integers(2**63 - 1))
            if self.arm == "ordinary":
                panel = draw(key, **self.opts, extra=True)
            else:
                arm = (
                    self.arm
                    if self.arm != "random"
                    else self.np_random.choice(["left", "right", "control"])
                )
                panel = getattr(generate(key, **self.opts), arm)
        row = int(self.np_random.integers(self.n))
        if self.one_error:
            draw_id = int(self.np_random.integers(10 * self.m))
            self._episode = FaultEpisode(
                panel, row, self.budget, flip=draw_id if draw_id < self.m else None
            )
        else:
            self._episode = Episode(panel, row, self.budget)
        tab = self._episode.observe().table
        if (tab.n, tab.m) != (self.n, self.m):
            raise ValueError("pool size mismatch")
        self._grade = None
        self._done = False
        return self._output(), {}

    def action_masks(self):
        """Legal unused queries and report actions, with no hidden information."""
        if self._done:
            raise RuntimeError("reset is required")
        obs = self._episode.observe()
        mask = np.zeros(self.m + 3 * int(self.track != "select"), dtype=bool)
        mask[list(obs.available)] = True
        mask[self.m :] = True
        if self.track == "submit":
            # sb3-contrib expects one mask per action component concatenated.
            return np.r_[mask, np.ones(2 * self.n + self.m + 1, dtype=bool)]
        return mask

    def _finish(self, report):
        self._done = True
        if report is None:
            self._grade = (-1, (("valid", False), ("status", "illegal")))
            return self._output(), -1.0, True, False, {"valid": False, "status": "illegal"}
        result = self._episode.submit(report)
        info = {
            "valid": result.valid,
            "status": report.verdict,
            "unjustified": result.unjustified,
            "spent": result.spent,
        }
        # Keep a separate record. A wrapper can mutate the returned info in place.
        self._grade = (result.reward, tuple(info.items()))
        return self._output(), float(result.reward), True, False, info

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        try:
            a = np.asarray(action)
        except (TypeError, ValueError, OverflowError):
            return self._finish(None)
        if a.dtype.kind not in "iu" or not self.action_space.contains(a):
            return self._finish(None)
        op = int(a[0]) if self.track == "submit" else int(a)
        if op < self.m:
            if op not in self._episode.observe().available:
                return self._finish(None)
            obs = self._episode.measure(op)
            # In the one-error task a separator may have already been used.
            # Once all tests are spent the interpreter still owes a verdict.
            if self.track == "select" and (not obs.available or not obs.table.splitters(obs.live)):
                return self._finish(self._interpreter(obs.table, obs.history))
            return self._output(), 0.0, False, False, {}
        verdict = ("identified", "ambiguous", "unresolved")[op - self.m]
        if self.track == "submit":
            ids = tuple(int(i) for i in np.nonzero(a[1:-1])[0])
            sep = None if a[-1] == self.m else int(a[-1])
        else:
            obs = self._episode.observe()
            ids = indices(obs.live)
            sep = (
                next(iter(obs.table.splitters(obs.live)), None) if verdict == "unresolved" else None
            )
        return self._finish(Report(verdict, ids, sep))

    def render(self):
        if self.render_mode == "ansi":
            obs = self._episode.observe()
            return f"{obs.remaining} left | {obs.history} | candidates {indices(obs.live)}"
        return None


for name, track in [
    ("ProbeFork-v0", "verdict"),
    ("ProbeFork-Select-v0", "select"),
    ("ProbeFork-Submit-v0", "submit"),
]:
    if name not in gym.registry:
        gym.register(id=name, entry_point="probefork.gym:ProbeEnv", kwargs={"track": track})

if "ProbeFork-OneError-v0" not in gym.registry:
    gym.register(
        id="ProbeFork-OneError-v0",
        entry_point="probefork.gym:ProbeEnv",
        kwargs={"track": "select", "one_error": True},
    )


if "ProbeFork-Pooled-v0" not in gym.registry:
    gym.register(id="ProbeFork-Pooled-v0", entry_point="probefork.pooled_gym:PooledEnv")


if "ProbeFork-Counts-v0" not in gym.registry:
    gym.register(id="ProbeFork-Counts-v0", entry_point="probefork.implicit_gym:CountsEnv")


if "ProbeFork-Calibrate-v0" not in gym.registry:
    gym.register(id="ProbeFork-Calibrate-v0", entry_point="probefork.calibration_gym:CalibrationEnv")


if "ProbeFork-Feedback-v0" not in gym.registry:
    gym.register(id="ProbeFork-Feedback-v0", entry_point="probefork.feedback_gym:FeedbackEnv")


class EvidencePriority(gym.Wrapper):
    """Terminal credit for training on noiseless ProbeFork reports.

    This changes the objective. Read the original return in terminal
    info["verified_reward"] and evaluate with an unwrapped reward.
    Illegal actions receive the lowest utility even at a conclusive state.
    """

    def __init__(self, env):
        base = env.unwrapped
        if not isinstance(base, ProbeEnv) or base.one_error:
            raise ValueError("use a noiseless ProbeFork environment")
        super().__init__(env)

    def action_masks(self):
        return self.env.unwrapped.action_masks()

    def step(self, action):
        from .credit import priority_reward

        obs, r, done, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        if done != base._done or (not done and r != 0):
            raise ValueError("place EvidencePriority before reward or termination wrappers")
        if not done:
            return obs, r, done, truncated, info
        grade, fields = base._grade
        if r != grade or any(info.get(k) != v for k, v in fields):
            raise ValueError("place EvidencePriority before reward or report transformations")
        terminal = base._episode.observe()
        ready = not terminal.table.splitters(terminal.live)
        n = terminal.table.n
        utility = -2 * n - 1 if info["status"] == "illegal" else priority_reward(n, ready, grade)
        details = dict(info, verified_reward=float(grade), conclusive=ready)
        return obs, float(utility), done, truncated, details

if "ProbeFork-Unknown-v0" not in gym.registry:
    gym.register(id="ProbeFork-Unknown-v0", entry_point="probefork.unknown_gym:UnknownEnv")

if "ProbeFork-Placement-v0" not in gym.registry:
    gym.register(id="ProbeFork-Placement-v0", entry_point="probefork.placement_gym:PlacementEnv")

if "ProbeFork-Retest-v0" not in gym.registry:
    gym.register(id="ProbeFork-Retest-v0", entry_point="probefork.retest_gym:RetestEnv")
