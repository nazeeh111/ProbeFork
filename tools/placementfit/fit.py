"""Model, random streams, trajectory returns and gradient descent for the audit."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import torch
from torch.nn.functional import linear

from .cells import NEXT, digest, require

MODES = ("plan", "near", "next", "masked", "assisted", "default", "net", "sample",
         "together", "apart", "together_rl", "apart_rl")
SEEDS = tuple(range(26001, 26025))


def draws(seed, steps):
    gen = np.random.Generator(np.random.PCG64(26000000+seed))
    ids = gen.integers(64 if seed == 619 else 1024, size=(steps, 32), dtype=np.int64)
    names = gen.integers(16, size=(steps, 32), dtype=np.int64)
    noise = gen.gumbel(size=(steps, 32, 2, 3, 7))
    separate = ids.copy()
    separate[1::2] = ids[::2] ^ 1
    # Recover the corresponding (row, column) in the apart schedule.
    k = np.arange(ids.size).reshape(ids.shape)
    row = 2*(k//64) + k % 2
    col = (k//2) % 32
    batches = {"natural": (ids, names, noise), "apart": (separate, names, noise),
               "together": tuple(x[row, col] for x in (separate, names, noise))}
    arrays = {}
    for label, (x, y, g) in batches.items():
        arrays[label+"_indices"] = x
        arrays[label+"_names"] = y
        arrays[label+"_gumbel"] = np.frombuffer(bytes.fromhex(digest(g.tobytes())), dtype="u1")
    return arrays, {k: tuple(map(torch.from_numpy, v)) for k, v in batches.items()}


def init(seed, mode):
    gen = torch.Generator().manual_seed(seed)
    shape = (16, 13) if mode == "net" else (1, 2)
    scale = 1.0 if mode in ("default", "net") else 0.05

    def weights(size):
        x = torch.empty(size, dtype=torch.float64)
        torch.nn.init.kaiming_uniform_(x, a=math.sqrt(5), generator=gen)
        return (scale*x).requires_grad_()
    w = weights(shape)
    bound = 1 / math.sqrt(shape[1])
    v = torch.empty(shape[0], dtype=torch.float64).uniform_(-bound, bound, generator=gen)
    b = (scale*v).requires_grad_()
    if mode == "net":
        return {"0.weight": w, "0.bias": b, "2.weight": weights((1, 16))}
    return {"weight": w, "bias": b}


def extend(x, d):
    idx = NEXT[d]
    return x.index_select(1, idx.reshape(-1)).view(len(x), *idx.shape).sum(3)


def restrict(x, mask):
    """Inactive cells have no outgoing probability and are handled at their leaf."""
    return x.masked_fill((~mask) & mask.any(2, keepdim=True), -torch.inf)


def prices(params, observations, valid, mode):
    depth = {"near": 1, "next": 2}.get(mode, 3)

    def predict(x):
        if mode == "net":
            latent = torch.tanh(linear(x, params["0.weight"], params["0.bias"]))
            return (x[..., 0]*32) * linear(latent, params["2.weight"])[..., 0]
        z = linear(x[..., 1:], params["weight"], params["bias"])[..., 0]
        return 3*x[..., 0]*torch.tanh(z*4)

    estimates = list(map(predict, observations))

    @cache
    def q(d, limit):
        v = estimates[d]
        if limit > 1 and d < 2:
            mask = valid[d+1]
            deeper = restrict(q(d+1, limit-1), mask).amax(2)
            v = torch.where(mask.any(2), deeper, v)
        return extend(v, d)

    result = [q(d, min(3-d, depth)) for d in range(3)]
    q.cache_clear()
    return result


def integrate(q, valid, reward):
    result = reward[-1]
    for d in reversed(range(3)):
        mask = valid[d]
        distribution = restrict(q[d], mask).softmax(2)
        expected = (distribution*extend(result, d)).sum(2)
        result = torch.where(mask.any(2), expected, reward[d])
    return result.flatten()/32


def sample(q, valid, reward, words, names, noise):
    # Keep world codes outside the actor. Use one fresh bit only after selecting its test.
    batch_ids = torch.arange(len(words)).repeat_interleave(2)
    ids = torch.arange(len(batch_ids))
    world = words[batch_ids, names[batch_ids] + 16*(ids % 2)]
    alive = torch.ones_like(ids, dtype=torch.bool)
    state = torch.zeros_like(ids)
    earned = torch.zeros_like(ids, dtype=torch.float64)
    logp = torch.zeros_like(earned)
    moves = []
    for d, estimates in enumerate(q):
        scored = estimates[batch_ids, state]
        mask = valid[d][batch_ids, state]
        scores = restrict(scored.unsqueeze(1), mask.unsqueeze(1))[:, 0]
        pick = torch.argmax(scores+noise[:, :, d, :].reshape(-1, 7), dim=1)
        lp = torch.log_softmax(scores, dim=1)[ids, pick]
        ready = mask.any(1)
        earned[alive & ~ready] = (reward[d][batch_ids, state] > 0).double()[alive & ~ready]
        alive = alive & ready
        logp = logp + lp*alive
        moves.append(pick.masked_fill(~alive, -1))
        bit = (world >> pick) & 1
        state = NEXT[d][state, pick, bit]
    earned[alive] = (reward[3][batch_ids, state] > 0).double()[alive]
    return torch.stack(moves, 1), earned, logp


def loss_at(params, data, mode, item, baseline):
    indices, names, noise = item
    xs, legal, rewards = [[a.index_select(0, indices) for a in group] for group in data[:3]]
    q = prices(params, xs, legal, mode)
    if mode.endswith("_rl") or mode == "sample":
        acts, gains, lp = sample(q, legal, rewards, data.words[indices], names, noise)
        coeff = gains-baseline
        loss = -(lp*coeff).mean()
        return loss, gains, dict(actions=acts.numpy().astype(np.int8), baseline=baseline,
                                 multiplier=coeff.numpy())
    gains = integrate(q, legal, rewards)
    return -gains.mean(), gains, {}


def fit(mode, seed, data, batch):
    params = init(seed, mode)
    opt = torch.optim.Adam(list(params.values()), lr=.005, foreach=False)
    mu = .5
    steps = []
    record = {}
    for t, item in enumerate(zip(*batch, strict=True)):
        opt.zero_grad(set_to_none=True)
        loss, gains, aux = loss_at(params, data, mode, item, mu)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0,
                                              error_if_nonfinite=True, foreach=False)
        if t in (0, len(batch[0])-1):
            record["first" if t == 0 else "last"] = torch.cat(
                [p.grad.flatten() for p in params.values()]).numpy()
        steps.append(dict(loss=loss.item(), norm=norm.item(), rewards=gains.detach().numpy(), **aux))
        if aux:
            mu = 0.95*mu + 0.05*gains.mean().item()
        opt.step()
    record.update({k: np.array([s[k] for s in steps]) for k in steps[0]})
    arrays = {k: p.detach().numpy() for k, p in params.items()}
    require(all(np.isfinite(x).all() for x in (*arrays.values(), *record.values())), "NaN")
    return arrays, record
