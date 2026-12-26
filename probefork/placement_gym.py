"""Play one or more matched placement pairs in the unknown-setting interface."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .placement import Placement, generate_placement
from .unknown_gym import UnknownEnv


class PlacementEnv(UnknownEnv):
    """Sample an instrument, then an arrangement, setting and name independently.

    The default instrument comes from the circuit training set. Supply a
    sequence of Placements to work with a fixed train or transfer split.
    Neither the pairing nor the drawn indices are additional observations.
    """

    def __init__(self, *, pool=None, arrangement=None, track="select", render_mode=None):
        super().__init__(problem="generated", n=16, m=6, budget=3, bits=0,
                         target="specimen", track=track, render_mode=render_mode)
        if arrangement not in (None, "A", "B"):
            raise ValueError("choose A or B or allow random arrangements")
        if pool is None:
            pool = (generate_placement(125000069, attempts=1),)
        devices = []
        for p in pool:
            if type(p) is not Placement:
                raise ValueError("provide a sequence of placements")
            p.check()
            devices.append(tuple((arms, np.array([t.compile().rows() for t in arms], np.int8))
                                 for arms in p.arrangements()))
        if not devices:
            raise ValueError("empty placement pool")
        self._devices = tuple(devices)
        self._choice = arrangement

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        device = self._devices[int(self.np_random.integers(len(self._devices)))]
        index = int(self.np_random.integers(2)) if self._choice is None else int(self._choice == "B")
        self._fixed, self._rows = device[index]
        # Continue the same random stream when sampling the actual setting and row.
        return super().reset(options=options)
