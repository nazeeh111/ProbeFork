"""Optimize on separate sets of left and right names, with a trusted final reader."""

from __future__ import annotations

from functools import cache

from . import VIEWS, records, require


def combine(a, b, paid=0):
    return a[0] + b[0], a[1] + b[1] - paid


def show(value):
    return [value[0], -value[1]]


class Exact:
    """The joint recurrence is specialized to the first unmatched budget."""

    def __init__(self, k, guarded):
        self.k = k
        self.width, self.data = records(k, guarded)
        self.n = len(self.data["left"])
        self.all = (1 << self.n) - 1
        self.columns = [
            [
                sum(1 << i for i, w in enumerate(self.data[arm]) if w >> j & 1)
                for j in range(self.width)
            ]
            for arm in ("left", "right", "base")
        ]
        self.single = cache(self._single)
        self.joint = cache(self._joint)
        self.conflicts = set()

    def _single(self, arm, live, h):
        n = live.bit_count()
        value = (int(n == 1), 0)
        action = None
        if h and n > 1:
            for j, mask in enumerate(self.columns[arm]):
                yes = live & mask
                if yes and yes != live:
                    candidate = combine(
                        self.single(arm, live ^ yes, h - 1)[0], self.single(arm, yes, h - 1)[0], n
                    )
                    if candidate > value:
                        value, action = candidate, j
        return value, action

    def _joint(self, x, y, h):
        """Each result has a score and the two actions to use if that arm is true."""
        na, nb = x.bit_count(), y.bit_count()
        stop = ((int(na == 1) + int(nb == 1), 0), (None, None))
        if not h:
            return stop, stop
        require(na == nb, "unequal masses before deadline")
        if na <= 1:
            return stop, stop
        options = [stop, stop]
        different = False
        for j, (a, b) in enumerate(zip(*self.columns[:2], strict=True)):
            u, v = x & a, y & b
            different |= u.bit_count() != v.bit_count()
            if (u == 0 and v == 0) or (u == x and v == y):
                continue
            zero = self.joint(x ^ u, y ^ v, h - 1)
            one = self.joint(u, v, h - 1)
            for mode in (0, 1):
                candidate = combine(zero[mode][0], one[mode][0], na + nb)
                if candidate > options[mode][0]:
                    options[mode] = (candidate, (j, j))
        if different:
            require(h == 1, "arm revealed before final decision")
            a, i = self.single(0, x, h)
            b, j = self.single(1, y, h)
            options[1] = combine(a, b), (i, j)
            if options[1][0][0] > options[0][0][0]:
                self.conflicts.add((x, y))
        if h == 1:
            require(
                options[1][0] == combine(self.single(0, x, h)[0], self.single(1, y, h)[0]),
                "last test cannot attain both known choices",
            )
        return tuple(options)

    def values(self):
        a, b = [self.single(side, self.all, self.k + 1)[0] for side in (0, 1)]
        raw, counts = self.joint(self.all, self.all, self.k + 1)
        known = combine(a, b)
        require(raw[0] <= counts[0] <= known, "information ordering")
        return {
            "left": show(a),
            "right": show(b),
            "known": show(known),
            "raw": show(raw[0]),
            "counts": show(counts[0]),
        }

    def choose(self, view, side, x, y, h):
        if view == "known":
            return self.single(side, (x, y)[side], h)[1]
        return self.joint(x, y, h)[VIEWS.index(view)][1][side]

    def follow(self, x, y, j, answer):
        a = x & self.columns[0][j]
        b = y & self.columns[1][j]
        return (a, b) if answer else (x ^ a, y ^ b)

    def replay(self, view):
        """Evaluate the stored actions at every arm and true name."""
        total = []
        for side, key in enumerate(("left", "right")):
            solved = cost = 0
            for w in self.data[key]:
                x = y = self.all
                used = set()
                while len(used) <= self.k:
                    h = self.k + 1 - len(used)
                    j = self.choose(view, side, x, y, h)
                    if j is None:
                        break
                    require(j not in used, "repeated action")
                    used.add(j)
                    x, y = self.follow(x, y, j, w >> j & 1)
                solved += int((x, y)[side].bit_count() == 1)
                cost += len(used)
            total.append([solved, cost])
        result = [sum(v) for v in zip(*total, strict=True)]
        require(result == self.values()[view], "replay differs from optimum")
        return total

    def clear(self):
        self.single.cache_clear()
        self.joint.cache_clear()
