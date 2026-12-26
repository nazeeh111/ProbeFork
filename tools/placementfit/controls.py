"""Check first losses by a forward pass through all histories, then test gradients."""

from __future__ import annotations

import argparse
from collections import Counter
from math import log

import numpy as np
import torch

from .__main__ import compare
from .cells import LEVELS, NEXT, grid, require, training
from .fit import MODES, SEEDS, draws, fit, init, loss_at


def streams(seed):
    """Recover the two integer streams and extreme-value perturbations from raw PCG words."""
    schedules = draws(seed, 384)[1]
    raw = np.random.PCG64(26000000+seed).random_raw(384*32*43)
    w = 384*32
    z = schedules["natural"]
    for i, shift in [(0, 22), (1, 28)]:
        actual = raw[:w].view("<u4")[i*w:(i+1)*w] >> shift
        require(np.array_equal(actual, z[i].numpy().ravel()), "integer stream")
    u = (raw[w:] >> 11)*2.**-53
    require((u > 0).all(), "zero uniform requires rejection")
    check = np.fromiter((-log(-log(1-x)) for x in u), float)
    require(np.max(np.abs(check-z[2].numpy().ravel())) < 1e-14, "Gumbel stream")
    for select, batch in zip(schedules["apart"], schedules["together"], strict=True):
        old, new = (x.numpy().reshape(192, 64, -1) for x in (select, batch))
        require(np.array_equal(old[:, :32], new[:, ::2]), "first arrangement lost")
        require(np.array_equal(old[:, 32:], new[:, 1::2]), "second arrangement lost")


def check_cells(rows, data):
    """Literal row-by-row grouping without the compressed intersection recurrence."""
    for i, (left, right) in enumerate(rows[:4]):
        answers = np.array([[int(col) >> j & 1 for col in arm]
                            for arm in (left, right) for j in range(16)])
        for d, layer in enumerate(LEVELS):
            for k, state in enumerate(layer):
                keep = np.ones(32, bool)
                for test, bit in state:
                    keep &= answers[:, test] == bit
                group = answers[keep]
                count = len(group)
                if d < 3:
                    ok = np.array([len(set(x)) > 1 for x in group.T])
                    require(np.array_equal(data.valid[d][i, k].numpy(), ok), "legality")
                n = len(set(np.where(keep)[0] % 16))
                require(data.reward[d][i, k].item() == count*(n == 1), "credit")
                if d == 0:
                    continue
                size = sorted((int(keep[:16].sum()), int(keep[16:].sum())))
                distinct = len(set(map(tuple, group)))
                x = [t for c in (count, n, distinct, *size) for t in (c/32, 1/(c+1))]
                ones = group.sum(0)
                balance = 2*np.minimum(ones, count-ones)/max(1, count)
                x.extend([(balance > 0).mean(), balance.mean(), balance.max()])
                require(np.array_equal(x, data.features[d-1][i, k].numpy()), "net features")


def objective(coeff, data, indices, mode, actions, trace=None):
    """NumPy scoring and forward policy probabilities instead of backward training credit."""
    valid = [v[indices].numpy() for v in data.valid]
    credit = [v[indices].numpy() for v in data.reward]
    leaf = []
    for xx in data.features:
        x = xx[indices].numpy()
        if mode == "net":
            hidden = np.tanh(x @ coeff[:208].reshape(16, 13).T+coeff[208:224])
            leaf.append(32*x[..., 0]*(hidden @ coeff[224:]))
        else:
            leaf.append(x[..., 0]*3*np.tanh(4*(x[..., 1:] @ coeff[:2]+coeff[2])))
    steps = {"near": 1, "next": 2}.get(mode, 3)
    transitions = [v.numpy() for v in NEXT]

    def estimate(d, depth):
        values = leaf[d]
        if depth > 1 and d < 2:
            future = estimate(d+1, depth-1)
            if trace is not None:
                trace[d+1, depth-1] = future
            best = future.max(-1)
            values = np.where(np.isfinite(best), best, values)
        z = values[:, transitions[d]].sum(-1)
        return np.where(valid[d], z, -np.inf)

    probabilities = []
    for d in range(3):
        z = estimate(d, steps)
        safe_max = np.where(valid[d].any(-1), z.max(-1), 0)
        p = np.exp(z-safe_max[..., None])
        probabilities.append(p/p.sum(-1, keepdims=True).clip(min=1))

    if actions is None:
        # A particular path has one probability per matching world. Accumulate
        # the probabilities of different query orders reaching the same cell.
        reach = np.ones((len(indices), 1))
        result = 0.
        for d, p in enumerate(probabilities):
            result += (reach*credit[d]*(~valid[d].any(-1))).sum()
            flow = reach[..., None]*p
            reach = np.zeros((len(indices), len(LEVELS[d+1])))
            for answer in range(2):
                np.add.at(reach.T, transitions[d][:, :, answer], flow.transpose(1, 2, 0))
        return (result + (reach*credit[-1]).sum())/(32*len(indices))
    actual, names = actions
    system = np.arange(len(indices)).repeat(2)
    word = data.words[indices].numpy()[system, names[system]+np.tile([0, 16], len(indices))]
    cell = np.zeros(len(system), int)
    gain = np.zeros(len(system))
    logp = np.zeros(len(system))
    for d, chosen in enumerate(actual.T):
        buy = chosen >= 0
        stop = ~buy if d == 0 else ~buy & (actual[:, d-1] >= 0)
        gain[stop] = credit[d][system[stop], cell[stop]] > 0
        px = probabilities[d][system[buy], cell[buy], chosen[buy]]
        logp[buy] += np.log(px)
        bit = (word[buy] >> chosen[buy]) & 1
        cell[buy] = transitions[d][cell[buy], chosen[buy], bit]
    last = actual[:, -1] >= 0
    gain[last] = credit[-1][system[last], cell[last]] > 0
    return (logp*(gain-.5)).mean()


def crossing(estimate, weights, vector):
    """Find a competing lookahead choice that strictly overtakes the central winner."""
    original = {}
    estimate(weights, original)
    for sign in (-1, 1):
        changed = {}
        estimate(weights+sign*1e-6*vector, changed)
        for key, cells in original.items():
            depth = key[0]
            for i, j in np.argwhere(cells.argmax(-1) != changed[key].argmax(-1)):
                center, end = cells[i, j], changed[key][i, j]
                a, b = center.argmax(), end.argmax()
                gap = center[a]-center[b]
                if gap > 1e-12 and end[b]-end[a] > 1e-12:
                    return (int(i), LEVELS[depth][j], int(a), int(b), float(gap))
    return None


def grids_for(pilot):
    rows = training(False, pilot)
    grids = {k: grid(rows, k) for k in ("plan", "masked", "net", "assisted")}
    grids["pair"] = grid(training(True, pilot), "plan")
    check_cells(rows, grids["net"])
    return grids


def finite_differences(seed, grids):
    schedules = draws(seed, 8 if seed == 619 else 384)[1]
    for mode in MODES:
        group = mode.removesuffix("_rl")
        paired = group in ("apart", "together")
        data = grids["pair"] if paired else grids.get(group, grids["plan"])
        draw = tuple(x[0] for x in schedules[group if paired else "natural"])
        params = init(seed, mode)
        loss, _, extra = loss_at(params, data, mode, draw, .5)
        loss.backward()
        weights = np.concatenate([p.detach().numpy().ravel() for p in params.values()])
        gradient = np.concatenate([p.grad.numpy().ravel() for p in params.values()])
        # After the first bias correction Adam reduces to a scalar operation.
        step = torch.optim.Adam(list(params.values()), lr=.005, foreach=False)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1., foreach=False)
        step.step()
        clipped = gradient * min(1., 1/(np.linalg.norm(gradient)+1e-6))
        next_weights = weights - .005*clipped/(np.abs(clipped)+1e-8)
        actual = np.concatenate([p.detach().numpy().ravel() for p in params.values()])
        require(np.max(np.abs(actual-next_weights)) < 1e-13, mode, "first Adam step")
        actions = (extra["actions"], draw[1].numpy()) if extra else None

        def obj(w, trace=None):
            return -objective(w, data, draw[0], mode, actions, trace)

        require(abs(obj(weights)-loss.item()) < 2e-12, mode, "forward loss")
        if len(weights) == 3:
            vectors = np.eye(3)
        else:
            v = np.random.default_rng(512).normal(size=(4, len(weights)))
            vectors = v/np.linalg.norm(v, axis=1)[:, None]

        def errors(eps):
            fd = [(obj(weights+eps*v)-obj(weights-eps*v))/(2*eps) for v in vectors]
            return np.abs(fd - vectors @ gradient)

        coarse = errors(1e-6)
        fine = errors(5e-8)
        for i in np.flatnonzero(coarse >= 1e-7):
            witness = crossing(obj, weights, vectors[i])
            require(witness, seed, mode, "unexplained coarse derivative", coarse[i])
            print("Changed maximizer", seed, mode, int(i), float(coarse[i]), float(fine[i]),
                  witness, flush=True)
        yield mode, len(vectors), float(fine.max())


def corruptions():
    data = grid(training(True, pilot=True), "plan")
    w, logbook = fit("apart_rl", 619, data, draws(619, 8)[1]["apart"])
    x = {**logbook, **w}
    signed = x["rewards"].copy()
    signed[signed == 0] = -0.
    bad = [dict(x, rewards=signed), dict(x, bias=x["bias"].astype(np.float32)),
           dict(x, last=x["last"][None, :]), dict(x, norm=x["norm"]*np.nan),
           dict(x, actions=x["actions"][::-1]), dict(x, extra=x["bias"]),
           dict(x, first=x["last"]), dict(x, weight=np.nextafter(x["weight"], np.inf)),
           {k: v for k, v in x.items() if k != "loss"}]
    for case in bad:
        try:
            compare(x, case, "deliberate change")
        except ValueError:
            continue
        raise AssertionError("accepted a corrupted record")
    print("Rejected", len(bad), "deliberately altered records.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="include all study seeds")
    args = p.parse_args()
    torch.set_num_threads(1)
    corruptions()
    maximum, counts = Counter(), Counter()
    for seeds in ([(619,), SEEDS] if args.all else [(619,)]):
        grids = grids_for(seeds == (619,))
        for seed in seeds:
            if seed != 619:
                streams(seed)
            for mode, n, error in finite_differences(seed, grids):
                counts[mode] += n
                if error >= 1e-7:
                    print("Large discrepancy", seed, mode, error, flush=True)
                maximum[mode] = max(error, maximum[mode])
            print(seed, "checked", flush=True)
    for mode in MODES:
        print(mode, counts[mode], "directions, max absolute difference", maximum[mode])
    require(max(maximum.values()) < 1e-7, "fine directional derivative")
