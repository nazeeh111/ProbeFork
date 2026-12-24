"""Independent verification of the three information sets in the marker family."""

from __future__ import annotations

from collections import Counter

VIEWS = ("raw", "counts", "known")
ARMS = ("left", "right", "base")


def require(value, *message):
    if not value:
        raise AssertionError(message)


def rejects(function, *args, error=ValueError, **kwargs):
    try:
        function(*args, **kwargs)
    except error:
        return
    raise AssertionError(("expected rejection", function.__name__))


def records(k, guarded=True):
    """Build the small tables from ordinary-site lists in increasing canonical order."""
    require(3 <= k <= 8, "finite order")
    width = k + 2 + 2 * guarded
    L = 1 << (k - 1)
    e = 1 << (width - 1)
    sites = []
    for c in range(L):
        parity = c.bit_count() & 1
        sites.extend(
            [(c, 0, 1), (c, 1, 0), (c + L, parity, 1 - parity), (c + 2 * L, 1 - parity, parity)]
        )
    if guarded:
        for i in (0, 1):
            sites.extend(
                [(4 * L + i, 0, 0), (4 * L + i, 1, 1), (12 * L + i, 0, 0), (5 * L + 2, i, 1 - i)]
            )
    data = sorted(sites)
    left = tuple(w + a * e for w, a, b in data)
    right = tuple(w + b * e for w, a, b in data)
    ordinary = tuple(w for w, a, b in data)
    return width, {"left": left, "right": right, "base": ordinary}


def fixed(k, guarded):
    """Verify every fixed batch by literal projection, including the named match."""
    width, data = records(k, guarded)
    a, b = data["left"], data["right"]
    n = len(a)
    require(len(set(a)) == len(set(b)) == n, "distinct words")
    require(n == (1 << (k + 1)) + 8 * guarded, "population")
    columns = [[sum(w >> j & 1 for w in v) for j in range(width)] for v in (a, b)]
    require(columns[0] == columns[1], "column counts")
    if guarded:
        size = 1 << (k - 1)
        x = k - 1
        require(columns[0][x] == size + 2 and columns[0].count(size + 2) == 1, "x not unique")
        require(2 * max(columns[0]) < n and size in a and size not in b, "signed permutation test")
    discrepancy = 0
    for mask in range(1 << width):
        x, y = ([w & mask for w in table] for table in (a, b))
        u, v = Counter(x), Counter(y)
        if u != v:
            require(mask.bit_count() > k, "labeled mismatch", k, mask)
            discrepancy += 1
        require(sorted(u.values()) == sorted(v.values()), "profile mismatch", k, mask)
        require(
            all((u[p] == 1) == (v[q] == 1) for p, q in zip(x, y, strict=True)),
            "named mismatch",
            mask,
        )
    return {
        "rows": n,
        "width": width,
        "batches": 1 << width,
        "different_above_k": discrepancy,
        "ones": columns[0],
    }
