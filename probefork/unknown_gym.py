"""Gymnasium control and explicit proofs under a hidden instrument setting."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .core import Report, Table
from .generate import generate
from .unknown import TARGETS, UnknownEpisode, UnknownObservation, label_groups, label_panels


class UnknownEnv(gym.Env):
    """Select measurements or propose the complete surviving set of worlds.

    On the six settings, bits reveals label memberships. On generated pairs
    one bit reveals the setting. All unused tests are legal, even constants.
    No information from a privately informed reader reaches the controller.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, *, target="joint", track="select", problem="labels", domain="circuit",
                 budget=3, bits=0, mode="train", n=16, m=6, render_mode=None):
        super().__init__()
        if (problem not in ("labels", "generated") or target not in TARGETS
                or track not in ("select", "submit") or render_mode not in (None, "ansi")
                or domain not in ("circuit", "optics")):
            raise ValueError("invalid observation or simulator choice")
        if type(bits) is not int or type(budget) is not int:
            raise ValueError("budget and bits must be integers")
        self._fixed = self._rows = None
        if problem == "labels":
            self._groups = label_groups(bits)
            self._fixed = label_panels(budget, device="circuit" if domain=="circuit" else "grating")
            self._rows = np.array([p.compile().rows() for p in self._fixed], np.int8)
            self.s, self.n, self.m = self._rows.shape
        else:
            if bits not in (0, 1) or not 1 <= budget <= m+1:
                raise ValueError("a pair uses zero or one bit and at most m+1 purchases")
            if (type(n) is not int or type(m) is not int or not 8 <= n <= 24
                    or not 3 <= m <= 24 or mode not in ("train", "mechanism", "structure")):
                raise ValueError("invalid generator parameters")
            self.s, self.n, self.m = 2, n, m+1
            self._groups = ((0,), (1,)) if bits else ((0, 1),)
        self.opts = dict(domain=domain, mode=mode, n=n, m=m)
        self.target, self.track = target, track
        self.budget = budget
        self.render_mode = render_mode
        self.observation_space = spaces.Dict({
            "predictions": spaces.MultiBinary((self.s, self.n, self.m)),
            "possible": spaces.MultiBinary(self.s),
            "readings": spaces.Box(-1, 1, (self.m,), dtype=np.int8),
            "remaining": spaces.Box(0, budget, (1,), dtype=np.int32),
            "target": spaces.Discrete(len(TARGETS)),
        })
        self.action_space = (spaces.Discrete(self.m+1) if track == "select" else
                             spaces.MultiDiscrete([self.m+3] + [2]*(self.s*self.n)+[self.m+1]))
        self._episode = None
        self._done = True

    def _obs(self):
        state = self._episode.observe()
        readings = np.full(self.m, -1, dtype=np.int8)
        possible = np.zeros(self.s, dtype=np.int8)
        possible[list(state.settings)] = 1
        for j, b in state.history:
            readings[j] = b
        return dict(predictions=self._rows.copy(), possible=possible, readings=readings,
                    remaining=np.array([state.remaining], np.int32),
                    target=TARGETS.index(self.target))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._fixed is None:
            family = generate(int(self.np_random.integers(2**63-1)), **self.opts)
            panels = (family.left, family.right)
            self._rows = np.array([p.compile().rows() for p in panels], np.int8)
        else:
            panels = self._fixed
        setting = int(self.np_random.integers(self.s))
        row = int(self.np_random.integers(self.n))
        group = next(g for g in self._groups if setting in g)
        self._episode = UnknownEpisode(panels, setting, row, self.budget, allowed=group,
                                       target=self.target)
        self._done = False
        return self._obs(), {}

    def action_masks(self):
        """Mask unavailable purchases, leaving all report fields unconstrained."""
        if self._done:
            raise RuntimeError("reset required")
        width = self.m+1 if self.track == "select" else int(self.action_space.nvec.sum())
        mask = np.ones(width, dtype=bool)
        mask[:self.m] = False
        mask[list(self._episode.observe().available)] = True
        return mask

    def _finish(self, report):
        score = self._episode.submit(report)
        self._done = True
        info = dict(valid=score.valid, spent=score.spent, unjustified=score.unjustified)
        return self._obs(), float(score.reward), True, False, info

    def step(self, action):
        if self._done:
            raise RuntimeError("reset required")
        state = self._episode.observe()
        # A masked entry can evade bounds checks and disappear on iteration.
        if np.ma.isMaskedArray(action):
            return self._finish(None)
        try:
            action = np.asarray(action)
        except (TypeError, ValueError, OverflowError):
            return self._finish(None)
        if action.dtype.kind not in "iu" or not self.action_space.contains(action):
            return self._finish(None)
        submit = self.track == "submit"
        first = int(action[0]) if submit else int(action)
        if first < self.m:
            if first not in state.available:
                return self._finish(None)
            state = self._episode.measure(first)
            if not submit and not state.remaining:
                return self._finish(state.prove())
            return self._obs(), 0.0, False, False, {}
        if not submit:
            return self._finish(state.prove())
        verdict = ("identified", "ambiguous", "unresolved")[first-self.m]
        sep = int(action[-1])
        candidates = []
        for indice, flag in enumerate(action[1:-1]):
            if flag:
                s, row = divmod(indice, self.n)
                # Out-of-group marks must be rejected rather than filtered.
                local = state.settings.index(s) if s in state.settings else len(state.settings)
                candidates.append(local*self.n + row)
        return self._finish(Report(verdict, tuple(candidates), sep if sep < self.m else None))

    def render(self):
        if self.render_mode != "ansi" or self._episode is None:
            return None
        state = self._episode.observe()
        return (f"{state.target} | settings {state.settings} | readings {state.history} | "
                f"{state.remaining} left")


def observation(data) -> UnknownObservation:
    """Reconstruct the public world table without the reset seed or environment."""
    active = tuple(int(i) for i in np.flatnonzero(data["possible"]))
    t = data["predictions"][list(active)].reshape(-1, len(data["readings"]))
    table = Table(len(t), tuple(sum(int(x) << i for i, x in enumerate(col)) for col in t.T))
    history = tuple((j, int(x)) for j, x in enumerate(data["readings"]) if x >= 0)
    return UnknownObservation(table, active, TARGETS[int(data["target"])], history,
                              int(data["remaining"][0]))


def action(data, test=None):
    """Encode a purchase or an exact world certificate on the submit track."""
    s, n, m = data["predictions"].shape
    row = np.zeros(2+s*n, dtype=np.int64)
    row[-1] = m
    state = observation(data)
    if test is not None:
        if type(test) is not int or test not in state.available:
            raise ValueError("invalid test")
        row[0] = test
        return row
    report = state.prove()
    row[0] = m+("identified", "ambiguous", "unresolved").index(report.verdict)
    for setting, i in state.worlds():
        row[1+setting*n+i] = 1
    if report.separator is not None:
        row[-1] = report.separator
    return row
