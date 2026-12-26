"""Solve the experiment as a finite history tree. No simulator or learning imports."""

from __future__ import annotations

from functools import cache

# Use increasing membership masks. Bit j indicates whether j is even.
SETTINGS = tuple(a for a in range(16) if a.bit_count() == 2)
MODES = ("assisted", "specimen", "complete")
ALL = (1 << len(SETTINGS)) - 1


def members(mask):
    return tuple(i for i in range(6) if mask & (1 << i))


def require(ok, *details):
    if not ok:
        raise ValueError(*details)


class Panels:
    """Every setting by specimen pair is one equally likely trial."""

    def __init__(self, h):
        require(type(h) is int and 3 <= h <= 10, "check budgets 3 through 10")
        self.h = h
        self.mass = 1 << h
        self.width = h + 3
        self.labels = (h - 1, h, h + 1, h + 2)
        # Enumerate by setting, context, then label. The name omits the
        # one context bit that can change if the instrument changes.
        self.worlds = tuple(
            (s, (label, x & ((1 << (h - 2)) - 1)), x | (1 << self.labels[label]))
            for s, even in enumerate(SETTINGS)
            for x in range(1 << (h - 1))
            for label in range(4)
            if (x.bit_count() + ((even >> label) & 1)) % 2 == 1
        )
        self.arms = [0] * 6
        self.ones = [0] * self.width
        self.same_name = {}
        self.same_word = {}
        for i, (s, name, word) in enumerate(self.worlds):
            self.arms[s] |= 1 << i
            self.same_name[name] = self.same_name.get(name, 0) | (1 << i)
            self.same_word[word] = self.same_word.get(word, 0) | (1 << i)
            for j in range(self.width):
                if (word >> j) & 1:
                    self.ones[j] |= 1 << i
        require(len(self.worlds) == 6 * self.mass, "missing worlds")
        require(all(x.bit_count() == self.mass for x in self.arms), "arm mass")
        require(all(x.bit_count() == 6 for x in self.same_name.values()), "name mass")
        require(all(x.bit_count() == 3 for x in self.same_word.values()), "word mass")
        self.start = [sum(self.arms[i] for i in members(g)) for g in range(64)]

    def stop(self, live):
        """Earned mass on stopping now, in MODES order."""
        i = (live & -live).bit_length() - 1
        _, name, word = self.worlds[i]
        n = live.bit_count()
        return (
            sum((live & s).bit_count() == 1 for s in self.arms),
            n if not live & ~self.same_name[name] else 0,
            n if not live & ~self.same_word[word] else 0,
        )

    def solve(self):
        """Maximize successful worlds, then minimize total readings on all worlds."""

        @cache
        def action(live, left):
            n = live.bit_count()
            earned = self.stop(live)
            best = [(v, 0) for v in earned]
            # The last objective distinguishes membership in a complete
            # response class from identifying the setting and specimen.
            mix = (n * int(n == 1), n * int(n == 2), n * int(n == 3)) if earned[-1] else (0, 0, 0)
            unique = True
            if left and earned[-1] < n:
                for ones in self.ones:
                    one = live & ones
                    zero = live ^ one
                    if not zero or not one:
                        continue
                    a, am, au = action(zero, left - 1)
                    b, bm, bu = action(one, left - 1)
                    for i, ((s, p), (t, q)) in enumerate(zip(a, b, strict=True)):
                        candidate = (s + t, p + q - n)
                        if i == 2 and candidate >= best[i]:
                            new = (am[0] + bm[0], am[1] + bm[1], am[2] + bm[2])
                            if candidate > best[i]:
                                mix, unique = new, au and bu
                            else:
                                unique = unique and au and bu and new == mix
                        if candidate > best[i]:
                            best[i] = candidate
            return best, mix, unique

        result = {}
        for g in range(1, 64):
            row, mix, unique = action(self.start[g], self.h)
            require(unique and sum(mix) == row[-1][0], "class counts can vary", self.h, g)
            result[g] = (tuple((s, -c) for s, c in row), mix)
        size = action.cache_info().currsize
        action.cache_clear()
        return result, size
