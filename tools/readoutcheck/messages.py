"""Generate every central partition and every nonadaptive local partition."""

from __future__ import annotations

from itertools import combinations

from .literal import SETTINGS, ALL, MODES, members, require


def partitions(i=0, groups=()):
    """Add the next setting to one part or open the next part."""
    if i == 6:
        yield tuple(sorted(groups))
        return
    y = 1 << i
    yield from partitions(i + 1, (*groups, y))
    for j in range(len(groups)):
        yield from partitions(i + 1, (*groups[:j], groups[j] | y, *groups[j + 1 :]))


def local_code(labels):
    groups = {}
    for i, even in enumerate(SETTINGS):
        reply = tuple((even >> k) & 1 for k in labels)
        groups[reply] = groups.get(reply, 0) | (1 << i)
    return tuple(sorted(groups.values()))


def codes():
    central = set(partitions())
    require(len(central) == 203, "Bell number")
    local = set()
    for bits in range(4):
        by_size = {p for p in central if len(p) <= 1 << bits}
        local.update(local_code(js) for js in combinations(range(4), bits))
        require(local.issubset(by_size), "local partition missing")
        for p in by_size:
            require(
                sum(p) == ALL and sorted(i for g in p for i in members(g)) == list(range(6)),
                "incomplete code",
                p,
            )
        yield bits, False, sorted(by_size)
        yield bits, True, sorted(local)


def evaluate(rows, options):
    """Retain all tied optima and the complete success composition at any one."""
    results = {}
    for j, name in enumerate(MODES):
        best = (-1, 0)
        winners = []
        for p in options:
            value = (sum(rows[a][0][j][0] for a in p), -sum(rows[a][0][j][1] for a in p))
            if value > best:
                best = value
                winners.clear()
            if value == best:
                winners.append(p)
        results[name] = dict(solved=best[0], spent=-best[1], plans=len(winners), first=winners[0])
    mixes = {tuple(sum(rows[a][1][k] for a in p) for k in range(3)) for p in winners}
    require(len(mixes) == 1, "distinct class sizes under optimal encoders", winners)
    return results, next(iter(mixes))
