"""Independent counting by six-bit strips and a prefix digit DP for the z bits."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from functools import cache
from itertools import product
from random import Random

from probefork.implicit import (
    Implicit,
    ImplicitEpisode,
    ImplicitObservation,
    optimal_start_policy,
    shared_start,
    start_counts,
)
from tools.highstarts.construction import deletions, faces, rows

from . import ARMS, bounds, check, history, rejects, report_fields


class Reference:
    """Read the finite exceptional sites from the separate proof constructor.

    Use one strip per ordinary low word w. The number of z assignments
    preceding a name is computed from high to low, tracking parity and
    whether we still equal the upper bound. No production branch counts
    or production layout tables enter any of the expected values.
    """

    def __init__(self, k):
        self.order, self.d = k, k - 3
        self.e = k + 3
        self.length = 1 << self.d
        self.indicator = 1 << self.e
        self.seed = {}
        for a, b in rows(3):
            name = (a % 64) + self.indicator * (a // 64)
            self.seed[name] = (b % 64) + self.indicator * (b // 64)
        self.holes = defaultdict(list)
        for site in sorted(deletions(self.d)):
            self.holes[site % 64].append(site // 64)
        self.routes = list(faces(self.d))
        self.z_counts = cache(self._z_counts)
        self.removed = cache(self._removed)

    def names(self, site):
        if not 0 <= site < self.indicator:
            return ()
        z, w = divmod(site, 64)
        candidates = (site, site + self.indicator)
        if not z:
            return tuple(x for x in candidates if x in self.seed)
        if w % 8 == 7:
            return (candidates[(w // 8).bit_count() % 2 ^ (z.bit_count() % 2)],)
        holes = self.holes.get(w, [])
        i = bisect_left(holes, z)
        return () if i < len(holes) and holes[i] == z else candidates

    def word(self, name, arm):
        a, site = divmod(name, self.indicator)
        check(name in self.names(site), f"invalid candidate {name} for k={self.order}")
        if arm == "base":
            return site
        if arm == "left":
            return name
        if site < 64:
            return self.seed[name]
        equal = (site % 64) in (0, 56)
        return site + self.indicator * (a if equal else 1 - a)

    def _z_counts(self, mask, wanted, limit):
        """Counts for 1 <= z < limit, split by parity."""
        if limit <= 1:
            return (0, 0)
        lesser = [0, 0]
        equal = [1, 0]
        for j in reversed(range(self.d)):
            cap = ((limit - 1) >> j) & 1
            digits = ((wanted >> j) & 1,) if mask & (1 << j) else (0, 1)
            a, b = [0, 0], [0, 0]
            for parity, digit in product((0, 1), digits):
                target = parity ^ digit
                a[target] += lesser[parity]
                if digit < cap:
                    a[target] += equal[parity]
                if digit == cap:
                    b[target] += equal[parity]
            lesser, equal = a, b
        return (lesser[0] + equal[0] - int(not wanted), lesser[1] + equal[1])

    def _removed(self, w, mask, wanted, limit):
        sites = self.holes.get(w, [])
        return sum(z & mask == wanted for z in sites[: bisect_left(sites, limit)])

    def count_before(self, arm, transcript, limit):
        """Count compatible names in slices z < limit."""
        if not limit:
            return 0
        mask = sum(1 << j for j, _ in transcript)
        bits = sum(bit << j for j, bit in transcript)
        response = {
            "left": lambda x: x,
            "base": lambda x: x % self.indicator,
            "right": self.seed.__getitem__,
        }[arm]
        hits = sum((response(x) & mask) == bits for x in self.seed)
        mz = (mask % self.indicator) // 64
        wz = (bits % self.indicator) // 64
        levels = self.z_counts(mz, wz, limit)
        total = sum(levels)
        last = bool(mask & self.indicator)
        for w in range(64):
            if w & (mask % 64) != bits % 64:
                continue
            if w % 8 == 7:
                parity = ((w // 8).bit_count() % 2) ^ (arm == "right") ^ (bits // self.indicator)
                hits += levels[parity] if last else total
            else:
                valid = total - self.removed(w, mz, wz, limit)
                hits += valid if last else 2 * valid
        return hits

    def count(self, arm, transcript):
        return self.count_before(arm, transcript, self.length)

    def rank(self, arm, transcript, name):
        """Invert an observed rank, counting every earlier z and at most 64 sites."""
        z = (name % self.indicator) // 64
        preceding = self.count_before(arm, transcript, z)
        for site in range(z * 64, (z + 1) * 64):
            for item in self.names(site):
                value = self.word(item, arm)
                if all((value >> j) & 1 == bit for j, bit in transcript):
                    if item == name:
                        return preceding
                    preceding += 1
        raise ValueError("chosen rank is outside the named evidence")

    def clear(self):
        self.z_counts.cache_clear()
        self.removed.cache_clear()


def probes(reference, device):
    """Small and large ranks, holes, singleton colors and both readings of an anchor."""
    arm = device.arm
    rng = Random(reference.order + 5433)
    checked = empty = ranks = 0
    low = reference.indicator - 1
    selected = {0, 1, 7, 56, 63, 64, low, low - 1}
    for rows_ in reference.holes.values():
        for z in (rows_[0], rows_[len(rows_) // 2], rows_[-1]):
            selected.update(64 * z + w for w in (0, 1, 7, 25, 56, 63))
    for side in (0, 1):
        routes = [face for face in reference.routes if face.side == side]
        for i in {0, len(routes) // 2, len(routes) - 1}:
            if routes:
                selected.add(routes[i].anchor)
    selected.update(rng.randrange(reference.indicator) for _ in range(8))
    cases = {()}
    for site in selected:
        original = reference.names(site)
        for name in (site, site + reference.indicator):
            check(device.contains(name) == (name in original), "membership near an exception")
            if name in original:
                check(device.word(name) == reference.word(name, arm), "word near an exception")
            else:
                rejects(device.word, name)
        cases.add(history(low, site))
        if arm != "base":
            cases.add(history(low | reference.indicator, site))
            cases.add(history(low | reference.indicator, site | reference.indicator))
    for _ in range(40):
        mask = rng.randrange(1 << device.m)
        bits = rng.randrange(1 << device.m) & mask
        cases.add(history(mask, bits))
    for h in sorted(cases):
        want = reference.count(arm, h)
        check(device.count(reversed(h)) == want, f"large count at {h}")
        checked += 1
        if not want:
            empty += 1
            for fn in (device.prove, device.branches):
                rejects(fn, h)
            rejects(device.sample, 17, h)
            rejects(device.unrank, 0, h)
            continue
        report = device.prove(h)
        report_fields(report, h, want, lambda name: reference.word(name, arm))
        check(device.verify(h, report, budget=len(h)), "large evidence rejected")
        rejects(device.unrank, want, h)
        picks = {0, want - 1, want // 2, Random(17).randrange(want)}
        for rank in sorted(picks):
            name = device.unrank(rank, h)
            check(reference.rank(arm, h, name) == rank, f"large rank inversion at {h}")
            ranks += 1
        check(
            reference.rank(arm, h, device.sample(17, h)) == Random(17).randrange(want),
            "wrong sampled rank",
        )
        for j, branch in device.branches(h).items():
            check(
                branch == tuple(reference.count(arm, h + ((j, b),)) for b in range(2)),
                "incorrect large branch split",
            )
    return {"queries": checked, "empty": empty, "inverted_ranks": ranks}


def tree(reference, device):
    """Traverse every nonempty path by independent strip counts without expanding names."""
    arm, k = device.arm, device.order
    other = "right" if arm == "left" else "left"
    wins = []
    nodes = reached = alternate = alternate_wins = 0
    stack = [((), reference.count(arm, ()), reference.count(other, ()))]
    while stack:
        readings, size, twin = stack.pop()
        nodes += 1
        check(size == device.count(readings), "policy count disagrees")
        check(size == twin or len(readings) == k + 1, "early count difference")
        observation = ImplicitObservation(device, readings, k + 1 - len(readings))
        move = shared_start(k, readings, opening=arm)
        if size:
            action = optimal_start_policy(observation)
            if type(action) is int:
                check(action == move, "wrong prescribed tree")
            else:
                check(move is None or size == 1, "premature stop")
                report_fields(action, readings, size, lambda x: reference.word(x, arm))
                check(device.verify(readings, action, budget=k + 1), "policy terminal report")
        if move is not None:
            check(move in observation.available, "policy asked for an unavailable test")
            spent = underlying = 0
            for bit in (0, 1):
                h = readings + ((move, bit),)
                amount = reference.count(arm, h)
                opposite = reference.count(other, h)
                if amount or opposite:
                    stack.append((h, amount, opposite))
                spent += amount
                underlying += opposite
            check((spent, underlying) == (size, twin), "lost candidates in the reference recursion")
        else:
            reached += size
            alternate += twin
            alternate_wins += twin == 1
            if size == 1:
                wins.append(action.witnesses[0])
    check(reached == device.n and len(set(wins)) == len(wins) == bounds(k)[arm], "wrong result")
    check(
        alternate == device.n and alternate_wins == bounds(k)[other] - 1, "incorrect common bound"
    )
    if k >= 9:
        designated = {n for f in reference.routes for n in reference.names(f.anchor)}
        check(
            {n for n in wins if n % reference.indicator >= 64} == designated,
            "missing retained pair or an extraneous off-seed success",
        )
    return {
        "nodes": nodes,
        "attained": len(wins),
        "covered_per_arm": reached,
        "opposite_arm_wins": alternate_wins,
    }


def examples(reference, device):
    """Probe every seed row and the edge markers on both sides of the large layout."""
    names = list(reference.seed)
    for side in (0, 1):
        routes = [f for f in reference.routes if f.side == side]
        for i in {0, 1, len(routes) // 2, len(routes) - 2, len(routes) - 1}:
            names.extend(reference.names(routes[i].anchor))
    n = alternate = 0
    other = "right" if device.arm == "left" else "left"
    for name in names:
        path = ()
        word = reference.word(name, other)
        while (action := shared_start(device.order, path, opening=device.arm)) is not None:
            check(action not in dict(path) and len(path) <= device.order, "invalid common action")
            path += ((action, (word >> action) & 1),)
        alternate += reference.count(other, path) == 1
        game = ImplicitEpisode(device, name)
        view = game.observe()
        while True:
            move = optimal_start_policy(view)
            if type(move) is not int:
                size = reference.count(device.arm, view.history)
                report_fields(move, view.history, size, lambda x: reference.word(x, device.arm))
                result = game.submit(move)
                check(result.valid and result.reward == int(size == 1), "large episode")
                n += result.reward
                if name % reference.indicator >= 64:
                    check(result.reward == 1, "missed retained candidate")
                break
            view = game.measure(move)
    check(n == len(names) - len(reference.seed) + bounds(3)[device.arm], "wrong seed policy")
    check(
        alternate == len(names) - len(reference.seed) + bounds(3)[other] - 1, "common seed policy"
    )
    return {"selected_per_arm": len(names), "attained": n, "opposite_arm_wins": alternate}


def large(k):
    ref = Reference(k)
    check(start_counts(k) == bounds(k), "large-order arithmetic")
    out = {}
    for arm in ARMS:
        d = Implicit(k, arm)
        check(d.n == ref.count(arm, ()) == bounds(k)["rows"], "large population mismatch")
        stats = probes(ref, d)
        if arm != "base":
            stats["policy"] = tree(ref, d) if k <= 18 else examples(ref, d)
        out[arm] = stats
        ref.clear()
    return {"counts": bounds(k), "arms": out}
