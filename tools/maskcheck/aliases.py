"""Exact finite checks of the width bounds and the guarded arms with repeated words."""

from collections import Counter
from math import comb

from . import require, tables
from .direct import audit, report, solve, validate_ceiling
from .mixture import high_tags


def distance(width, arms, k, compact, weight):
    """Check strict majority and the full signed-distance polynomial identity."""
    if compact:
        center = 1
        delta = weight - 1, -(weight + 1), 1, 1
    elif weight == 1:
        center = 4
        delta = 0, -1, 2, -1
    elif weight == 2:
        center = 0
        delta = -1, 3, -2, 0
    else:
        center = 1
        delta = weight, -(weight + 2), 1, 1
    for arm in arms:
        signs = [sum(1 if w & (1 << j) else -1 for w in arm) for j in range(width)]
        require(all(signs), "tied column")
        require(sum((s > 0) << i for i, s in enumerate(signs)) == center, "wrong majority")
    a, b = (Counter((w ^ center).bit_count() for w in arm) for arm in arms)
    full = [a[d] - b[d] for d in range(width + 1)]
    predicted = [0] * (width + 1)
    for j, v in enumerate(delta):
        for h in range(k + 1):
            predicted[h + j] += v * (-1) ** h * comb(k, h)
    require(full == predicted and any(full), "signed obstruction")
    return full


def raw_path(w, k, compact):
    """A blind policy attaining the bound on each guarded family for k>=5."""
    e = k + (2 if compact else 4)
    c0 = 3 if compact else 5
    if w & 2:
        return (1, 0, *range(c0, e)) if w & 1 else (1, 0)
    if compact:
        return (1, 0, 2, c0, c0 + 1, e) if w & 5 == 5 else (1, 0, 2)
    if k == 4:
        if w & (1 << c0):
            return 1, c0, 3, e, 4
        return 1, c0, e, c0 + 1, 3 if w & ((1 << e) | (1 << (c0 + 1))) else 4
    return (1, 3, c0, c0 + 1, e, 4) if w & 8 else (1, 3)


def witness(k, family, weight):
    """Check every named path and reconstruct the final informative counts directly."""
    compact = family == "compact"
    width, arms = tables(k, family, True, weight)
    require(width == k + (3 if compact else 5), "width")
    polynomial = distance(width, arms, k, compact, weight)
    raw = counts = 0
    e = width - 1
    c0 = e - k + 1
    seen = {}
    for arm in arms:
        words = set(arm)
        projection = ((1 << k) - 1) << c0
        # Count all names, preserving alias multiplicities, for every context and e.
        groups = Counter(w & projection for w in arm if w & 1)
        for w in arm:
            if k >= 5 or not compact:
                pattern = 0
                hist = ()
                for j in raw_path(w, k, compact):
                    require(seen.setdefault(hist, j) == j, "raw action depends on hidden row")
                    require(not pattern & (1 << j), "repeated raw purchase")
                    pattern |= 1 << j
                    hist += ((j, (w >> j) & 1),)
                require(seen.setdefault(hist, None) is None, "stop depends on hidden row")
                require(pattern.bit_count() <= k + 1, "raw path over budget")
                raw += sum((u & pattern) == (w & pattern) for u in words) == 1

            key = w & projection
            c, s = (key & ((1 << e) - 1)) >> c0, key >> e
            # At the compact guards, two e=0 names occupy one class.
            extra = int(compact and c <= 2) * (1 + int(c < 2 and s == 0))
            p = groups[key] - extra - weight
            require(p in (0, 1), "unrecognized disclosure")
            tests = projection | (1 << p)
            counts += sum((u & tests) == (w & tests) for u in words) == 1
    size = 1 << (k - 1)
    if k >= 5 or not compact:
        require(raw == 2 * size * weight + 16 - 2 * (k == 4), "raw witness")
    require(counts == (4 * size - 6 * compact) * weight, "counts witness")
    return {"polynomial": polynomial, "raw": raw if seen else None, "counts": counts}


def exact(k, family, guarded, weight):
    width, arms = tables(k, family, guarded, weight)
    parts, first = audit(width, arms, k)
    scores, signals = solve(width, parts, k)
    n = len(arms[0])
    validate_ceiling(n, scores, k, weight)
    require(all(max(Counter(arm).values()) == weight for arm in arms), "wrong cap")
    small = family == "narrow"
    equal_laws = small and weight == 1
    require(first == (width + 1 if equal_laws else k + 1), "first difference")
    require(signals == (set() if equal_laws else {(2, k)}), "unexpected disclosure")
    raw, mask, counts, a, b = (v[0] for v in scores)
    require(raw == mask and counts == a + b, "views differ")
    size = 1 << (k - 1)
    result = report(n, width, None if equal_laws else first, scores, signals)
    if small:
        require(
            (n, raw, counts)
            == (2 * size * (weight + 2), 2 * size * (weight + 1), 4 * size * weight),
            "narrow value",
        )
    else:
        compact = family == "compact"
        require(n == 2 * size * (weight + 3) + 8 * guarded, "size")
        if guarded:
            delta = ({3: 0, 4: 6} if compact else {4: 14}).get(k, 16)
            require(raw == 2 * size * weight + delta, "guarded raw")
            require(a == b == (2 * size - 3 * compact) * weight, "guarded known")
            result["witness"] = witness(k, family, weight)
        else:
            require((raw, counts) == (2 * size * weight, 4 * size * weight), "compact core")
    return result


def verify():
    result = {}
    for weight in (1, 2, 3, 10):
        for k in (1, 3, 5):
            result[f"narrow-{k}-W{weight}"] = exact(k, "narrow", False, weight)
        result[f"compact-core-W{weight}"] = exact(1, "compact", False, weight)
        if weight >= 2:
            for k in (3, 4, 5):
                result[f"compact-{k}-W{weight}"] = exact(k, "compact", True, weight)
        result[f"guard-4-W{weight}"] = exact(4, "alias", True, weight)

    # Independent known-arm bases at weight one. Compare with unrestricted
    # histories for k=4. At larger orders exploit only tag permutations.
    for k in (4, 5, 6, 7):
        width, arms = tables(k, "alias", True, 1)
        scores, nodes = high_tags(k - 1, arms, slots=5)
        raw = (1 << k) + 16 - 2 * (k == 4)
        require(scores == (raw, raw, 2 << k, 1 << k, 1 << k), "distinct support base")
        result[f"support-{k}"] = {
            "width": width,
            "states": nodes,
            "scores": list(scores),
            "witness": witness(k, "alias", 1),
        }
    result["guard-5-W2"] = exact(5, "alias", True, 2)
    result["path-6-W3"] = witness(6, "alias", 3)
    result["compact-path-6-W3"] = witness(6, "compact", 3)
    return result
