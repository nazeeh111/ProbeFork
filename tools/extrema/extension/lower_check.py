"""Finite checks of the independent regular-tree lower bound and its tight cases."""

from functools import cache
from random import Random


def layouts(d):
    yield (-1, -1)
    yield (-1, 0)
    yield (0, 0)
    if d >= 2:
        yield (0, 1)


def model(d, extras):
    m = d + 2
    group = tuple(range(d)) + extras
    members = [[i for i, j in enumerate(group) if j == v] for v in range(d)]
    n = sum(len(js) == 1 for js in members)
    words = range(1 << m)
    co = tuple(sum(1 << w for w in words if (w >> j) & 1) for j in range(m))
    pure = [0, 0]
    for x in range(1 << d):
        w = sum(((x >> a) & 1) << j for j, a in enumerate(group) if a >= 0)
        pure[x.bit_count() % 2] |= 1 << w
    available = [w for w in words if not (pure[0] | pure[1]) & (1 << w)]

    @cache
    def best(s, budget):
        if s.bit_count() < 2 or budget == 0:
            return int(s.bit_count() == 1)
        v = 0
        for c in co:
            left = s & c
            if left and left != s:
                v = max(v, best(left, budget - 1) + best(s ^ left, budget - 1))
            if v == s.bit_count():
                break
        return v

    def charge(h):
        # At every regular history, keep all representatives of the
        # remaining unqueried groups available. The minimum is independent
        # of which of the two parities supplies the changing rows.
        @cache
        def tail(left, queried, base, live):
            if live.bit_count() < 2:
                return 0
            floor = 100000
            for k, js in enumerate(members):
                if not (left >> k) & 1:
                    continue
                whole = sum(1 << j for j in js)
                for j in js:
                    after = queried | (1 << j)
                    if left == 1 << k:
                        extra = [a for a in range(m) if not (after >> a) & 1]
                        assert len(extra) == 2
                        mixed = 0
                        for word in (base, base | whole):
                            if all(live & (1 << (word ^ (1 << a))) for a in extra):
                                mixed += 1
                        v = 2 * mixed - int(mixed == 2 and len(js) < 3)
                    else:
                        v = tail(left ^ (1 << k), after, base, live & ~co[j])
                        v += tail(left ^ (1 << k), after, base | whole, live & co[j])
                    floor = min(floor, v)
                    if floor == 0:
                        return 0
            return floor

        result = tail((1 << d) - 1, 0, 0, h)
        tail.cache_clear()
        return result

    def check(h):
        bound = charge(h)
        losses = [(h | r).bit_count() - best(h | r, d) for r in pure]
        assert bound <= min(losses), (d, extras, h, bound, losses)
        if bound == min(losses) or h.bit_count() <= n - 2:
            assert losses == [bound, bound], (d, extras, h, bound, losses)
        if h.bit_count() <= d + 1:
            assert losses[0] == losses[1], (d, extras, h, losses)
        if d > 2:
            best.cache_clear()
        return int(min(losses) == bound), int(losses[0] != losses[1])

    return available, check


def fixtures(d, available, random):
    if d <= 2:
        for mask in range(1 << len(available)):
            yield sum(1 << w for j, w in enumerate(available) if (mask >> j) & 1)
        return
    for c in range(1, min(2 * d + 5, len(available)) + 1):
        for _ in range(3 if d <= 5 else 1):
            yield sum(1 << w for w in random.sample(available, c))


if __name__ == "__main__":
    rng = Random(412)
    for d in range(1, 8):
        total = tight = gaps = 0
        for layout in layouts(d):
            available, check = model(d, layout)
            for H in fixtures(d, available, rng):
                exact, different = check(H)
                total += 1
                tight += exact
                gaps += different
        print("d", d, "cases", total, "bound tight", tight, "different", gaps, flush=True)
