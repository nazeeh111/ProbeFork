"""Independent finite checks for the three levels of observation and known control."""


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def tables(k, family, guarded=False, weight=1):
    """List ordinary sites in x,y,t,v,w order (omit unused positions), then the context."""
    # Low binary place is x. The first site at each p has multiplicity weight.
    payloads = {
        "routing": ((1, 0), (2, 0)),
        "balance": ((1, 2, 6, 4), (2, 1, 5, 4)),
        "alias": ((1, 2, 6, 4), (3, 5, 0, 4)),
        "narrow": ((1, 2, 0), (2, 1, 0)),
        "compact": ((1, 2, 6, 4), (3, 1, 4, 0)),
    }
    slots = {
        "routing": 2 + 2 * guarded,
        "balance": 3 + guarded,
        "alias": 3 + 2 * guarded,
        "compact": 3,
        "narrow": 2,
    }[family]
    e = 1 << (k - 1 + slots)
    rows = []
    for c in range(1 << (k - 1)):
        for p, sites in enumerate(payloads[family]):
            high = (c << slots) | (p ^ (c.bit_count() % 2)) * e
            for j, site in enumerate(sites):
                a = high | site
                rows.extend([(a, a ^ e)] * (weight if j == 0 else 1))
    if guarded and family in ("compact", "alias"):
        for c in (0, 1, 2):
            base = (c << slots) | (5 if family == "compact" else 12)
            for a in (base, base | e):
                rows.append((a, a))
            if c < 2:
                a = base if family == "compact" else base | 16
                rows.append((a, a))
    elif guarded:
        route = family == "routing"
        # At each of 0 and 1, an unchanged doubleton and an unchanged singleton.
        for c in (0, 1):
            base = (c << slots) | (4 if route else 0)
            for a in (base, base | e, base | 8):
                rows.append((a, a))
        base = (2 << slots) | (5 if route else 9)
        for a in (base, base | e):
            rows.append((a, a ^ e if route else a))
    return e.bit_length(), tuple(zip(*rows, strict=True))


# At orders 3 to 6, (raw successes, raw purchases, counts successes, counts purchases).
# The k=6 row is the finite base for stripping exchangeable high context bits.
GUARDED = {
    "routing": (
        (24, 164, 26, 190),
        (44, 352, 58, 398),
        (80, 640, 122, 862),
        (144, 1316, 250, 1902),
    ),
    "balance": ((16, 192, 18, 296), (28, 468, 34, 684), (48, 852, 66, 1596), (80, 1684, 130, 3660)),
}
