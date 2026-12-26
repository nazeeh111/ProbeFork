"""Cross-check fixed identities, co-occurrence of flags and all lower-order observations."""

from collections import Counter
from dataclasses import replace
from math import comb

from . import EXPECTED, bits, lift, require, seed
from .oracle import direct, paired, seed_subtrees, summary, terminal_data


def flags(pair):
    """Flag vectors are integers, one bit per batch mask including the empty set."""
    pair.validate()
    vectors = [0] * pair.n
    for mask in range(1 << pair.width):
        arms = [[w & mask for w in rows] for rows in (pair.left, pair.right)]
        a, b = map(Counter, arms)
        require(sorted(a.values()) == sorted(b.values()), "profile mismatch", mask)
        if mask.bit_count() <= pair.k:
            require(a == b, "labeled law mismatch", mask)
        flag = 1 << mask
        for i, (x, y) in enumerate(zip(*arms, strict=True)):
            require((a[x] == 1) == (b[y] == 1), "named flag mismatch", mask, i)
            if a[x] == 1:
                vectors[i] |= flag
    return vectors


def same_law(pair, vectors, prefix, selected):
    """Readings at prefix, jointly with all selected fixed-success flags."""
    def outcomes(rows):
        return Counter((w & prefix, v & selected)
                       for w, v in zip(rows, vectors, strict=True))
    return outcomes(pair.left) == outcomes(pair.right)


def audit(pair, level):
    vectors = flags(pair)
    h, m = pair.h, pair.width
    batches = range(1 << m)
    final = [t for t in batches if t.bit_count() == h]
    all_flags = (1 << len(batches)) - 1
    through_h = sum(1 << t for t in batches if t.bit_count() <= h)
    # Compare completion flags jointly within each permitted partial batch.
    # This level-2 check implies all the separate level-1 comparisons.
    prefixes = [p for p in batches if p.bit_count() <= h - 2]
    comparable = 0
    full_ok = local_ok = True
    for prefix in prefixes:
        active = [t for t in final if prefix & t == prefix]
        selected = sum(1 << t for t in active)
        require(same_law(pair, vectors, prefix, selected),
                "conditional completion flags differ", prefix)
        comparable += len(active)
        local_ok &= same_law(pair, vectors, prefix, through_h)
        full_ok &= same_law(pair, vectors, prefix, all_flags)
    require(comparable == comb(m, h) * (2**h - h - 1), "incomplete coverage")
    require(local_ok == (level != "extensions"), "unexpected affordable-vector outcome")
    require(full_ok == (level == "all"), "unexpected full-vector outcome")
    # Establish an actual difference on a final prefix. Test the marginal
    # for each completion separately, without comparing winner names.
    marginal_differences = []
    for t in final:
        winners = [i for i, v in enumerate(vectors) if v >> t & 1]
        for j in bits(t):
            prefix = t ^ j
            left, right = (Counter(rows[i] & prefix for i in winners)
                           for rows in (pair.left, pair.right))
            if left != right:
                marginal_differences.append((prefix, t))
    require(marginal_differences, "no difference in final-prefix reports")
    return dict(batches=len(batches), matched_through_k=sum(comb(m, i) for i in range(h)),
                early_prefixes=len(prefixes), matched_completion_records=comparable,
                all_affordable=local_ok, all_batches=full_ok, distinct_vectors=len(set(vectors)),
                final_marginal_differences=len(marginal_differences))


def bonus_value(d):
    """Return maximum successes and the count with the wrong one of the first two tests."""
    return ((11 << (d-1))-2, (5 << d)-2) if d else (4, 3)


def verify(name, d=0, *, codes=False, projections=True):
    pair = lift(name, d, codes=codes)
    pair.validate()
    out = dict(n=pair.n, width=pair.width, k=pair.k)
    if projections:
        level = ("all" if not name.endswith("6") else
                 "extensions" if name == "marginal6" else "affordable")
        out["reports"] = audit(pair, level)
    for side, rows in enumerate((pair.left, pair.right)):
        value, forced = direct(pair.width, rows, pair.h)
        a = out["AB"[side]] = dict(success=value[0], purchases=-value[1],
                                   forced=[v for v, _ in forced])
        if projections:
            counts, reachable = terminal_data(pair.width, rows, pair.h)
            require((value, forced) == summary(pair.width, pair.h, counts, reachable),
                    "one-bit optimizer discrepancy", name, d, side)
            a["reachable_prefixes"] = len(reachable)
        if not d:
            exact, branches = seed_subtrees(pair.width, rows)
            require(exact == tuple(a["forced"]) == EXPECTED[name][side], "seed values")
            a["branches"] = branches
        if not codes:
            require(value[0] == max(EXPECTED[name][side]) << d, "lifted optimum", name, d)
        else:
            best, wrong = bonus_value(d)
            start = 7 if name == "pinned8" else 6
            require(pair.n == (36 << d)-2 and pair.width == 2*pair.k+start-3, "wrong dimensions")
            require(value[0] == best and a["forced"][side] == best, "unexpected best start")
            require(a["forced"][1-side] == wrong, "opposite opening")
            require(max(x for j, x in enumerate(a["forced"]) if j != side) == wrong,
                    "another start is too good")
            if d:
                require(a["forced"][start:start+d] == [wrong]*d and a["forced"][-1] == wrong,
                        "share price")
    out["shared_start"] = max(x+y for x, y in zip(out["A"]["forced"], out["B"]["forced"],
                                                  strict=True))
    if name == "pinned8" and codes:
        pin_invariant(pair, d)
        out["signed_obstruction"] = True
    if projections:
        out["shared_tree"] = paired(pair.width, pair.left, pair.right, pair.h)
        require(out["shared_tree"] <= out["shared_start"], "common optimum inconsistency")
        if name in ("opening6", "value7"):
            require(out["shared_tree"] == (7 << d), "common tree bound")
    return out


def pin_invariant(pair, d):
    """Check the necessary marginals and the final support obstruction."""
    for rows in (pair.left, pair.right):
        def ones(j):
            return sum(w >> j & 1 for w in rows)

        minor = [min(ones(j), pair.n-ones(j)) for j in range(pair.width)]
        length = 1 << d
        require(minor[:7] == [18*length-1, 18*length-1, 6*length, 10*length-2,
                              14*length, 16*length, 14*length-2], "pinned marginals")
        require(minor[7:] == [17*length]*d + [length]*d +
                [17*length if d else 16], "remaining marginals")
        marked = [w for w in rows if w & 64]
        require([sum(w >> j & 1 for w in marked) for j in (0, 1)] ==
                [8*length-1, 6*length-1], "marked marginals")
        require({w & 3 for w in marked if w & 28 == 8} == {3}, "marker obstruction")


def controls():
    pair = seed("value7")
    vectors = flags(pair)
    # A permutation of name assignments leaves every unlabeled profile intact.
    # Swapping only the B readings at a doubleton need not preserve the flags.
    damaged = list(pair.right)
    damaged[6], damaged[7] = damaged[7], damaged[6]
    checks = [
        (lambda: flags(replace(pair, right=tuple(damaged))), "named flag mismatch"),
        (lambda: flags(replace(pair, right=pair.right[:-1] + (pair.right[0],))), "repeated word"),
        (lambda: flags(replace(pair, left=(pair.left[0] ^ 1,) + pair.left[1:])),
         "expected one changed test and at least one unchanged name"),
    ]
    rejected = []
    for run, why in checks:
        try:
            run()
        except ValueError as failure:
            require(failure.args[0] == why, "wrong rejection", why, failure.args)
            rejected.append(why)
        else:
            raise ValueError("accepted corruption", why)
    bad = vectors[:]
    bad[0] ^= 1
    require(not same_law(pair, bad, pair.e, (1 << (1 << pair.width))-1),
            "undetected change to conditional law")
    rejected.append("altered certificate vector")
    counts, live = terminal_data(pair.width, pair.left, pair.h)
    before = summary(pair.width, pair.h, counts, live)
    require(summary(pair.width, pair.h, counts, set()) != before, "accepted empty reachability")
    rejected.append("erased terminal bits")
    return rejected
