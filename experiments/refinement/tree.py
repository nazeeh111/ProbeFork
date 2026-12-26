"""Count worlds and names once, then compare many frozen utilities on those cells."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from probefork import Utility

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/"results/placement"
SEEDS = tuple(range(26001, 26025))


def require(ok, *message):
    if not ok:
        raise ValueError(*message)


def utilities(modes):
    result = {"hand": Utility(3, 1, -2)}
    for mode in modes:
        for s in SEEDS:
            label = f"{mode}-{s}"
            with np.load(STUDY/f"fit/{label}.npz", allow_pickle=False) as archive:
                result[label] = Utility(*archive["weight"][0].tolist(), archive["bias"].item())
    return result


def roster(models):
    return np.array([(m.a, m.b, m.c) for m in models.values()], dtype=np.float64)


@dataclass
class Level:
    mass: np.ndarray
    names: np.ndarray
    children: np.ndarray | None


def build(cases, n, depth):
    """A level contains one node per distinct (arrangement, live set).

    For two settings, bits 0..n-1 encode setting zero. No empty branch
    needs a node. A -1 child indicates a constant or previously bought test.
    """
    require(depth > 0 and n > 0 and len(cases), "invalid search")
    width = len(cases[0])
    cells = [(i, (1 << (2*n))-1) for i in range(len(cases))]
    mask = (1 << n)-1
    result = []
    for d in range(depth+1):
        mass = np.array([w.bit_count() for _, w in cells], dtype=np.int32)
        names = np.array([((w & mask) | (w >> n)).bit_count() for _, w in cells],
                         dtype=np.int32)
        links = None
        if d < depth:
            links = np.full((len(cells), width, 2), -1, dtype=np.int32)
            more = {}
            for i, (case, w) in enumerate(cells):
                for j, c in enumerate(cases[case]):
                    one = w & c
                    if 0 < one < w:
                        links[i, j, 0] = more.setdefault((case, w ^ one), len(more))
                        links[i, j, 1] = more.setdefault((case, one), len(more))
            cells = list(more)
        result.append(Level(mass, names, links))
    return result


def utilities_at(grid, weights, copies):
    """Replicating each setting scales mass, keeping distinct names fixed."""
    a, b, c = weights.T
    leaves = []
    for cell in grid:
        s = copies*cell.mass[:, None]
        repeated = s-cell.names[:, None]
        leaves.append((3*s)*np.tanh(4*(a*(1/s)+b*(2*repeated/s)+c)))
    return leaves


def greedy(grid, weights, horizon, copies=1, *, chunk=8192):
    """Bellman backups use unrounded values, with rounding only for acting."""
    leaves = utilities_at(grid, weights, copies)
    count = len(grid)-1
    require(1 <= horizon <= count and copies >= 1, "invalid horizon or copy count")
    sets = [None]*count
    # Work backwards on (starting depth, number of simulated purchases).
    # Backup at most once when search runs to the actual terminal level.
    previous = {count: leaves[-1]}
    for d in reversed(range(count)):
        link = grid[d].children
        depth = min(count-d, horizon)
        stage = {0: leaves[d]}
        need = range(1, depth+1) if horizon < count else (depth,)
        for look in need:
            child = previous[look-1] if look > 1 else leaves[d+1]
            current = leaves[d].copy()
            if look == depth:
                winners = np.zeros(current.shape, dtype=np.uint16)
            for start in range(0, len(link), chunk):
                sl = slice(start, start+chunk)
                best = np.full_like(current[sl], -np.inf)
                raw = link[sl]
                for j in range(raw.shape[1]):
                    ids = np.flatnonzero(raw[:, j, 0] >= 0)
                    if not len(ids):
                        continue
                    zero, one = raw[ids, j, :].T
                    total = child[zero]+child[one]
                    old = best[ids]
                    if look == depth:
                        a, b = np.rint(total*1e6), np.rint(old*1e6)
                        keep = np.where(a > b, 0, winners[sl][ids])
                        winners[sl][ids] = keep | np.where(a >= b, 1 << j, 0)
                    best[ids] = np.maximum(old, total)
                current[sl] = np.where(np.isfinite(best), best, current[sl])
            stage[look] = current
            if look == depth:
                sets[d] = winners
        previous = stage
    return sets


def tied(grid, masks):
    """Average fresh uniform choices and propagate exact extrema per reached history."""
    cols = masks[0].shape[1]
    for d in reversed(range(len(grid))):
        cells = grid[d]
        stop = (cells.mass*(cells.names == 1))[:, None]
        if d == len(masks):
            mean = np.broadcast_to(stop, (len(stop), cols)).astype(np.float64)
            purchases = np.zeros_like(mean)
            lo = hi = mean
            continue
        ties = masks[d]
        count = np.bitwise_count(ties)
        wins, cost = np.zeros(ties.shape), np.zeros(ties.shape)
        low, high = np.full(ties.shape, np.inf), np.zeros(ties.shape)
        for j in range(cells.children.shape[1]):
            row, policy = np.nonzero((ties >> j) & 1)
            a, b = cells.children[row, j].T
            require(np.all(a >= 0), "constant action")
            wins[row, policy] += mean[a, policy]+mean[b, policy]
            cost[row, policy] += purchases[a, policy]+purchases[b, policy]+cells.mass[row]
            low[row, policy] = np.minimum(low[row, policy], lo[a, policy]+lo[b, policy])
            high[row, policy] = np.maximum(high[row, policy], hi[a, policy]+hi[b, policy])
        active = count > 0
        mean = np.where(active, wins/np.maximum(1, count), stop)
        purchases = cost/np.maximum(1, count)
        lo, hi = np.where(active, low, stop), np.where(active, high, stop)
    return mean, purchases, lo.astype(int), hi.astype(int)
