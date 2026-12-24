"""Audit fixed projections and optimize over all adaptive policies through order k+1."""

from collections import Counter
from functools import cache

from . import GUARDED, require, tables


def signed_witness(width, arms, family):
    """Verify an invariant obstruction to any permutation with independent bit flips."""
    bits = [1 << i for i in range(width)]
    for arm in arms:
        ones = {b: sum(bool(w & b) for w in arm) for b in bits}
        require(max(ones.values()) * 2 < len(arm), "possible polarity flip")
        require([b for b in bits if ones[b] == ones[1]] == [1], "x is ambiguous")
        if family == "balance":
            # x is fixed, so the joint count with x is invariant as well.
            joint = {b: sum(bool(w & 1) and bool(w & b) for w in arm) for b in bits}
            same = [b for b in bits if (ones[b], joint[b]) == (ones[4], joint[4])]
            require(same == [4], "t is ambiguous")
    word = 1 if family == "routing" else 5
    require((word in arms[0]) != (word in arms[1]), "missing support obstruction")


def project(classes, bought):
    """Map each observed answer to (number of names, number of complete classes)."""
    cells = {}
    for full, size in classes.items():
        w = full & bought
        mass, count = cells.get(w, (0, 0))
        cells[w] = mass + size, count + 1
    return cells


def audit(width, arms, k):
    """Compare every fixed batch, including those longer than the budget."""
    classes = tuple(map(Counter, arms))

    def partition(arm):
        groups = {}
        for i, word in enumerate(arm):
            groups.setdefault(word, []).append(i)
        return {tuple(ids) for ids in groups.values()}

    require(partition(arms[0]) == partition(arms[1]), "full-word classes changed by name")
    e = 1 << (width - 1)
    require({a ^ b for a, b in zip(*arms, strict=True)} <= {0, e}, "ordinary change")
    parts = {}
    first = width + 1
    for bought in range(1 << width):
        depth = bought.bit_count()
        pa, pb = (project(c, bought) for c in classes)
        require(sorted(pa.values()) == sorted(pb.values()), "fixed profile")
        require(
            all(
                (pa[a & bought][1] == 1) == (pb[b & bought][1] == 1)
                for a, b in zip(*arms, strict=True)
            ),
            "named diagnosis",
        )
        if depth <= k:
            by_size = [Counter((w & bought, n) for w, n in arm.items()) for arm in classes]
            require(by_size[0] == by_size[1], "labeled counts by class size")
        if pa.keys() != pb.keys() or any(pa[w][0] != pb[w][0] for w in pa):
            first = min(first, depth)
        if depth <= k + 1:
            parts[bought] = pa, pb
    return parts, first


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def solve(width, parts, k):
    """Optimize (successes, negative purchases) for raw, mask, counts, A and B."""
    bits = [1 << j for j in range(width)]
    disclosures = set()

    @cache
    def visit(bought, word):
        a, b = (arm.get(word, (0, 0)) for arm in parts[bought])
        na, nb = a[0], b[0]
        stop_a = (na if a[1] == 1 else 0, 0)
        stop_b = (nb if b[1] == 1 else 0, 0)
        best = [add(stop_a, stop_b)] * 3 + [stop_a, stop_b]
        if not na + nb or bought.bit_count() == k + 1:
            return tuple(best)
        require(na == nb, "unequal prefix mass")
        mask_diff = counts_diff = False
        for bit in bits:
            if bit & bought:
                continue
            # Try every unused test, including those that return a constant.
            child = bought | bit
            ones_a, ones_b = (arm.get(word | bit, (0, 0))[0] for arm in parts[child])
            mask_diff |= (0 < ones_a < na) != (0 < ones_b < nb)
            counts_diff |= ones_a != ones_b
            lo, hi = visit(child, word), visit(child, word | bit)
            for view, charge in enumerate([na + nb] * 3 + [na, nb]):
                count, neg_cost = add(lo[view], hi[view])
                best[view] = max(best[view], (count, neg_cost - charge))
        for index, differs in ((1, mask_diff), (2, counts_diff)):
            if differs:
                disclosures.add((index, bought.bit_count()))
                best[index] = add(best[3], best[4])
        return tuple(best)

    result = visit(0, 0)
    visit.cache_clear()
    return result, disclosures


def check_family(k, family, guarded=False, weight=1):
    width, arms = tables(k, family, guarded, weight)
    if guarded:
        signed_witness(width, arms, family)
    else:
        require(all(a ^ b == 1 << (width - 1) for a, b in zip(*arms, strict=True)), "flip")
    parts, first = audit(width, arms, k)
    require(first == k + 1, "order of first count discrepancy")
    scores, signals = solve(width, parts, k)
    route = family == "routing"
    require(signals == ({(1, k), (2, k)} if route else {(2, k)}), "disclosure depths")
    size = 1 << (k - 1)
    n = (4 if route else 2 * (weight + 3)) * size + 8 * guarded
    require(len(arms[0]) == n, "population")
    require(len(set(arms[0])) == (4 if route else 8) * size + 8 * guarded, "class count")
    if guarded:
        r, rc, f, fc = GUARDED[family][k - 3]
    elif route:
        r, rc, f, fc = n, (4 * k + 10) * size, 2 * n, 2 * n * (k + 1)
    else:
        r, rc = 2 * weight * size, 2 * size * ((k + 2) * weight + 8)
        f, fc = 4 * weight * size, 2 * n * (k + 1)
    raw, counts, known_arm = (r, -rc), (f, -fc), (f // 2, -(fc // 2))
    expected = raw, counts if route else raw, counts, known_arm, known_arm
    require(scores == expected, (family, k, guarded, weight, scores, expected))
    validate_ceiling(n, scores, k, weight)
    return report(n, width, first, scores, signals)


def validate_ceiling(n, scores, k, weight):
    """Both normalized inequalities, evaluated as exact integer counts."""
    raw, mask, counts, a, b = scores
    require(raw <= mask <= counts <= add(a, b), "information order")
    x, y = mask[0] - raw[0], counts[0] - mask[0]
    require(weight * x + (weight + 3) * y <= weight * n, "class ceiling")
    z = (y + weight - 1) // weight
    require(x + y + 3 * z <= n, "integral population ceiling")
    require(x + y + weight * z <= weight * (2 << k), "integral leaf ceiling")


def report(n, width, first, scores, signals):
    return {
        "n": n,
        "width": width,
        "first": first,
        "signals": {"mask" if i == 1 else "counts": depth for i, depth in sorted(signals)},
        "totals": {
            view: [s, -cost]
            for view, (s, cost) in zip(("raw", "mask", "counts", "A", "B"), scores, strict=True)
        },
    }


def cases():
    for family in ("routing", "balance"):
        for k in range(1, 7):
            yield k, family, False, 1
            if k >= 3:
                yield k, family, True, 1
    for weight in (1, 2, 3, 10):
        for k in (1, 2, 3, 6):
            yield k, "alias", False, weight


def case_key(k, family, guarded=False, weight=1):
    suffix = "-guarded" if guarded else ""
    if family == "alias":
        suffix += f"-W{weight}"
    return f"{family}-{k}{suffix}"


def finite():
    return {case_key(*args): check_family(*args) for args in cases()}


def reject(message, operation, *args):
    try:
        operation(*args)
    except AssertionError as error:
        require(str(error) == message, ("wrong rejection", error))
        return
    raise AssertionError(f"missed negative control for {message}")


def controls():
    from .tags import certify

    # Permute two B names within an ordinary site. Full distributions are identical
    # to the originals, but one fixed batch now certifies a different name.
    width, (a, b) = tables(3, "balance", True)
    e = 1 << (width - 1)
    swapped = tuple(w ^ e if w in (0, e) else w for w in b)
    require(Counter(b) == Counter(swapped), "invalid permutation")
    reject("named diagnosis", audit, width, (a, swapped), 3)

    # Delete one unchanged singleton. The discrepancy still cancels through
    # depth k but unmatched high-order batches no longer have equal profiles.
    cropped = tuple(arm[:-3] + arm[-2:] for arm in (a, b))
    reject("fixed profile", audit, width, cropped, 3)

    # Both proposals win at h=4,...,8 and lose later. The tail check must
    # reject a finite fit whichever objective is eventually violated.
    late = [[((10, 0),) * 4, ((h, 0),) * 4] for h in range(4, 9)]
    reject("success inequality", certify, late)
    late = [[((10, -10),) * 4, ((10, h - 19),) * 4] for h in range(4, 9)]
    reject("purchase inequality", certify, late)

    # Simply repeating the original first signature twice conceals both x and y counts.
    width, arms = tables(2, "balance", weight=2)
    parts, first = audit(width, arms, 2)
    scores, signals = solve(width, parts, 2)
    require(first == 4 and not signals, "unexpected early count disclosure")
    require(scores == ((8, -72),) * 3 + ((8, -60),) * 2, "alias control")
    doubled = report(len(arms[0]), width, first, scores, signals)

    # After the last answer, informative tests may differ even on the bare core.
    width, arms = tables(3, "balance")
    bought = (1 << width) - 1 - 2 - 4  # all context bits, e and x
    t_values = [{w & 4 for w in arm if w & bought == 1} for arm in arms]
    require(t_values == [{0}, {0, 4}], "terminal mask control")

    return {
        "swapped_names": "named diagnosis rejected",
        "unpaired_guard": "fixed profile rejected",
        "late_changes": ["success inequality rejected", "purchase inequality rejected"],
        "double_first_balance": doubled,
        "post_deadline_t": [sorted(x) for x in t_values],
    }
