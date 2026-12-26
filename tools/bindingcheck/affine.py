"""An independent upper bound for *all* d >= 3, using affine functions of 2**(d-3)."""

from functools import cache

from . import require, seed


def opening_bounds(name, side):
    """Each tuple (a,b) bounds successes by a + b*(2**(d-3)-1)."""
    board = seed(name)
    m = board.width - 1
    require(name in ("opening7", "pinned8") and side in (0, 1), "unknown opening")
    rows = (board.left, board.right)[side]
    templates = (57, 58) if m == 6 else (121, 122)
    core = (1 << len(rows)) - 1
    sites = 3 << len(rows)
    words = rows + tuple(j | board.e for j in templates)
    columns = [sum(1 << i for i, word in enumerate(words) if word >> j & 1)
               for j in range(m + 1)]

    def add(left, right):
        return left[0] + right[0], left[1] + right[1]

    @cache
    def pure(live, depth):
        """Seed objective on a cell containing no added rows."""
        if live.bit_count() < 2:
            return live.bit_count()
        if depth == 0:
            return 0
        return max((pure(live & b, depth-1) + pure(live & ~b, depth-1)
                    for b in columns if (live & b) and (live & ~b)), default=0)

    @cache
    def upper(live, tags, ordinary):
        scale = 8 >> tags
        if not live & sites:
            success = pure(live, 3-ordinary) * scale
            return success, success
        if tags == 3 or ordinary == 3:
            # An extra site is still present. Total population cannot
            # equal the available slots. One slot is necessarily lost.
            slots = scale << (3-ordinary)
            return slots-1, slots
        # Bounding intercept and slope separately is safe for every X >= 1.
        options = choices(live, tags, ordinary)
        return tuple(max(v) for v in zip(*options, strict=True))

    def choices(live, tags, ordinary):
        options = [
            add(upper(live & b, tags, ordinary+1), upper(live & ~b, tags, ordinary+1))
            if (live & b) and (live & ~b) else (0, 0)
            for b in columns[:m]
        ]
        # The first three share queries can never be the paid one here.
        options.append(add(upper(live, tags+1, ordinary), upper(live & core, tags+1, ordinary)))
        # A code purchase rules out core wins. Either the supply of new
        # names or leaf capacity gives a valid bound, so use one of them.
        x = (live & sites).bit_count()
        slots = (8 >> tags) << (3-ordinary)
        supply = (7*x, 8*x)
        capacity = (slots-int(bool(live & core)), slots)
        options.append(supply if supply[1] <= capacity[1] else capacity)
        return options

    bounds = choices(core | sites, 0, 0)
    require(bounds[side] == (42, 44), "affine best", bounds)
    require(bounds[1-side] == bounds[-2] == (38, 40), "affine runner-up", bounds)
    require(all(a <= 38 and b <= 40 for i, (a, b) in enumerate(bounds) if i != side),
            "uncovered competitor", bounds)
    pure.cache_clear()
    upper.cache_clear()
    return [list(v) for v in bounds]
