"""Gymnasium and Stable-Baselines3 entry points.

Import this module to register three views of the same task. The structured
view requires the full evidence set. The verdict view supplies bookkeeping,
and the selection view isolates experimental decisions from interpretation.
"""
from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .core import Episode, Report, indices, prove
from .generate import draw, generate


class ProbeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, *, domain="circuit", mode="train", n=16, m=6, budget=3,
                 arm="random", track="verdict", render_mode=None, pool=None):
        super().__init__()
        if track not in {"verdict","select","submit"}:
            raise ValueError("bad reporting track")
        if arm not in {"base","left","right","control","random","ordinary"}:
            raise ValueError("unknown menu")
        if render_mode not in {None,"ansi"} or type(budget) is not int or budget<1:
            raise ValueError("invalid render mode or budget")
        self.opts=dict(domain=domain, mode=mode, n=n, m=m)
        self.render_mode=render_mode
        self.track,self.arm=track,arm
        self.n,self.m,self.budget=n,m+int(arm!="base"),budget
        self.pool=tuple(pool) if pool is not None else ()
        self.observation_space=spaces.Dict({
            "predictions": spaces.MultiBinary((self.n,self.m)),
            "readings": spaces.Box(-1,1,(self.m,),dtype=np.int8),
            "remaining": spaces.Box(0,budget,(1,),dtype=np.int32)})
        if track=="submit":
            self.action_space=spaces.MultiDiscrete([self.m+3]+[2]*n+[self.m+1])
        else:
            self.action_space=spaces.Discrete(self.m+3*int(track=="verdict"))
        self._done=True

    def _output(self):
        obs=self._episode.observe()
        tested=np.full(self.m,-1,dtype=np.int8)
        for j,y in obs.history:
            tested[j]=y
        return {"predictions":np.asarray(obs.table.rows(),dtype=np.int8),
                "readings":tested,
                "remaining":np.asarray([obs.remaining],dtype=np.int32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.pool:
            panel=self.pool[int(self.np_random.integers(len(self.pool)))]
        else:
            key=int(self.np_random.integers(2**63-1))
            if self.arm=="ordinary":
                panel=draw(key,**self.opts,extra=True)
            else:
                arm=self.arm if self.arm!="random" else self.np_random.choice(["left","right","control"])
                panel=getattr(generate(key,**self.opts),arm)
        self._episode=Episode(panel,int(self.np_random.integers(self.n)),self.budget)
        tab=self._episode.observe().table
        if (tab.n,tab.m)!=(self.n,self.m):
            raise ValueError("pool size mismatch")
        self._done=False
        return self._output(),{}

    def action_masks(self):
        """Legal unused queries and report actions, with no hidden information."""
        if self._done:
            raise RuntimeError("reset is required")
        obs=self._episode.observe()
        mask=np.zeros(self.m+3*int(self.track!="select"),dtype=bool)
        mask[list(obs.available)]=True
        mask[self.m:]=True
        if self.track=="submit":
            # sb3-contrib expects one mask per action component concatenated.
            return np.r_[mask,np.ones(2*self.n+self.m+1,dtype=bool)]
        return mask

    def _finish(self, report):
        self._done=True
        if report is None:
            return self._output(),-1.,True,False,{"valid":False,"status":"illegal"}
        result=self._episode.submit(report)
        info={"valid":result.valid,"status":report.verdict,
              "unjustified":result.unjustified,"spent":result.spent}
        return self._output(),float(result.reward),True,False,info

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required")
        a=np.asarray(action)
        if a.dtype.kind not in "iu" or not self.action_space.contains(a):
            return self._finish(None)
        op=int(a[0]) if self.track=="submit" else int(a)
        if op<self.m:
            if op not in self._episode.observe().available:
                return self._finish(None)
            obs=self._episode.measure(op)
            if self.track=="select" and (not obs.remaining or not obs.table.splitters(obs.live)):
                return self._finish(prove(obs.table,obs.history))
            return self._output(),0.,False,False,{}
        verdict=("identified","ambiguous","unresolved")[op-self.m]
        if self.track=="submit":
            ids=tuple(int(i) for i in np.nonzero(a[1:-1])[0])
            sep=None if a[-1]==self.m else int(a[-1])
        else:
            obs=self._episode.observe()
            ids=indices(obs.live)
            sep=next(iter(obs.table.splitters(obs.live)),None) if verdict=="unresolved" else None
        return self._finish(Report(verdict,ids,sep))

    def render(self):
        if self.render_mode=="ansi":
            obs=self._episode.observe()
            return f"{obs.remaining} left | {obs.history} | candidates {indices(obs.live)}"
        return None


for name,track in [("ProbeFork-v0","verdict"),("ProbeFork-Select-v0","select"),
                   ("ProbeFork-Submit-v0","submit")]:
    if name not in gym.registry:
        gym.register(id=name,entry_point="probefork.gym:ProbeEnv",kwargs={"track":track})
