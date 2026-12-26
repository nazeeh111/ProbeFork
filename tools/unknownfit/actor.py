"""Run a policy on shared public histories, keeping the two settings hidden."""

from __future__ import annotations

from math import sqrt
from typing import NamedTuple

import torch

from . import require
from .geometry import CHILDREN, levels

INDEX = tuple(torch.from_numpy(x) for x in CHILDREN)


def cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def initialize(seed):
    params = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for d in range(3):
            key = f"{d}."
            w = torch.empty((16, 13), dtype=torch.float64)
            torch.nn.init.kaiming_uniform_(w, a=sqrt(5))
            b = torch.empty(16, dtype=torch.float64).uniform_(-1/sqrt(13), 1/sqrt(13))
            v = torch.empty((1, 16), dtype=torch.float64)
            torch.nn.init.kaiming_uniform_(v, a=sqrt(5))
            params[key+"0.weight"] = w.requires_grad_()
            params[key+"0.bias"] = b.requires_grad_()
            params[key+"2.weight"] = v.requires_grad_()
    require(sum(t.numel() for t in params.values()) == 720, "parameter count")
    return params


class Bank(NamedTuple):
    features: tuple
    legal: tuple
    masses: tuple
    words: torch.Tensor

    def select(self, ids):
        def subset(fields):
            return tuple(x[ids] for x in fields)
        return Bank(subset(self.features), subset(self.legal), subset(self.masses), self.words[ids])


def bank(table, masked):
    def split(arr):
        return tuple(torch.from_numpy(x).contiguous() for x in levels(arr))
    x, legal, mass = table.encode(masked)
    return Bank(split(x)[1:], split(legal)[:3], split(mass), torch.tensor(table.words).long())


def sum_pair(y, d):
    """Collect each unbought test's two next states and add their scores."""
    shape = (len(y), *INDEX[d].shape)
    return torch.index_select(y, 1, INDEX[d].ravel()).reshape(shape).sum(3)


def scores(params, features):
    """The only input to the heads is the vector describing a possible child."""
    out = []
    for d, state in enumerate(features):
        prefix = f"{d}."
        x = state.reshape(-1, 13)
        z = torch.addmm(params[prefix+"0.bias"], x, params[prefix+"0.weight"].T)
        value = torch.mm(torch.tanh(z), params[prefix+"2.weight"].T)
        out.append(sum_pair(value.reshape(state.shape[:2]), d))
    return out


def allowed(logit, legal):
    active = legal.any(-1)
    masked = torch.where(legal, logit, -torch.inf)
    return torch.where(active[..., None], masked, 0.), active


def integrate(logits, obs, target):
    """Sum child success counts over the two readings and average over possible tests."""
    reward = obs.masses[3][..., target]
    for d in (2, 1, 0):
        z, live = allowed(logits[d], obs.legal[d])
        totals = sum_pair(reward, d)
        value = (totals*torch.softmax(z, dim=-1)).sum(-1)
        reward = torch.where(live, value, obs.masses[d][..., target])
    return reward.flatten() / 32.


def play(logits, obs, target, names, noise):
    """Buy tests from reached public states. Reconstruct the terminal reward from scratch."""
    require(target in (0, 1), "sampled terminal score")
    m = 2*len(names)
    position = torch.arange(m)
    row = position // 2
    side = position % 2
    words = obs.words[row]
    secret = words[position, names[row] + 16*side]
    bought = torch.zeros(m, dtype=torch.long)
    node = torch.zeros_like(bought)
    likelihood = torch.zeros(m, dtype=torch.float64)
    active = torch.ones(m, dtype=torch.bool)
    history = []
    for d, values in enumerate(logits):
        available = obs.legal[d][row, node]
        z, split = allowed(values[row, node], available)
        active = active & split
        g = noise[:, :, d].reshape(m, 7)
        choice = (z.detach()+g).argmax(-1)
        likelihood = likelihood + active * torch.log_softmax(z, -1)[position, choice]
        bought |= (1 << choice)*active
        history.append(choice.masked_fill(~active, -1))
        node = INDEX[d][node, choice, (secret >> choice) & 1]
    live = ((words ^ secret[:, None]) & bought[:, None]) == 0
    by_setting = live.reshape(m, 2, 16)
    survivors = by_setting.any(1) if target == 0 else by_setting[position, side]
    wins = (survivors.sum(-1) == 1).to(torch.float64)
    return torch.stack(history, -1), wins, likelihood
