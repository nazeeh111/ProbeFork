"""Finite cell, projection, assignment and stopped-transcript checks."""

from collections import Counter
from itertools import combinations, product

from . import require
from .labels import z_word


def _refinement() -> dict:
    # In a cell with one changed singleton p and one changed doubleton z,
    # every unchanged y must allow z in the subcell of p,y agreements.
    # Try the maximal set of such y at once for each ordered p,z pair.
    checks = 0
    examples = 0
    for p, z in product(range(16), repeat=2):
        if p == z:
            continue
        eligible = [y for y in range(16) if y not in (p, z) and ((p ^ z) & (p ^ y)) == p ^ z]
        for j in range(4):
            bit = 1 << j
            if not (p ^ z) & bit:
                continue
            require(all((p ^ y) & bit for y in eligible), "singleton was blocked")
            checks += 1
            examples += len(eligible)
    return {"separating_tests": checks, "compatible_unchanged_sites": examples}


def _isolated(words: list[tuple], positions: tuple) -> set[int]:
    projections = [tuple(w[j] for j in positions) for w in words]
    counts = Counter(projections)
    return {j for j, w in enumerate(projections) if counts[w] == 1}


def _edge() -> dict:
    # Bits 0,1,2,3 are alpha, beta, h, e. The last bit records f.
    words = []
    for c, f in product(range(2), repeat=2):
        words.append((c, c, 0, c ^ f, f))
        for i in (0, 1):
            if f == 0:
                words.append((c, c, 1, i, f))
                words.append((c, 1 - c, 0, i, f))
            if f == c:
                words.append((c, 1 - c, 1, i, f))
    require(
        len(words) == 16 and len({w[:4] for w in words}) == 16, "full local cube when f is omitted"
    )
    for batch in combinations(range(4), 3):
        require(not _isolated(words, batch), "singleton with f unread")
    zero, one = [[w for w in words if w[-1] == f] for f in (0, 1)]
    require(len(zero) == 12 and len(one) == 4, "local sizes")
    for batch in combinations(range(4), 2):
        require(not _isolated(zero, batch), "pair singleton at f=0")
        target = {
            t
            for t, (_, _, h, i, _) in enumerate(one)
            if (3 in batch and (2 in batch or 1 - i in batch)) or (3 not in batch and h == 0)
        }
        require(_isolated(one, batch) == target, "local pair projections")
    single = []
    for j in range(4):
        target = {t for t, (_, _, h, i, _) in enumerate(one) if h == 0 and j == 1 - i}
        require(_isolated(one, (j,)) == target, "local single-test projections")
        single.append(len(target))
    require(single == [1, 1, 0, 0], "omitting one-test paths would be unsound")

    # A fixed local order and row describe a potential certification path.
    # If two paths could claim the same position for different rows, their
    # first divergence in a common tree must be a test read on both paths.
    paths = []
    for j in range(4):
        for seq in [(j,)] + [(j, k) for k in range(4) if k != j]:
            for t in _isolated(one, seq):
                w = one[t]
                if 3 in seq and 2 in seq:
                    continue  # the separately bounded pair h,e
                first = next(k for k in seq if k < 2)
                slot = (1 - first, w[first])
                if 3 in seq or len(seq) == 1:
                    require(slot[0] == w[3], "wrong address with e or with one test")
                if len(seq) == 1:
                    require(slot[1] == 1 - slot[0], "wrong endpoint with one test")
                paths.append((slot, w, seq))
    collisions = 0
    for (s, w, p), (t, z, q) in combinations(paths, 2):
        if s != t or w == z:
            continue
        collisions += 1
        require(
            all(w[k] == z[k] for k in set(p).intersection(q)),
            "a common tested coordinate may separate two assigned paths",
        )
    require(collisions > 0, "assignment check was vacuous")
    return {
        "line_counts": [len(zero), len(one)],
        "single_test_counts": single,
        "possible_ordered_paths": len(paths),
        "incompatible_collisions": collisions,
    }


def _transcripts() -> dict:
    # Fix a transcript through its third charge. It specifies some own
    # address bits, three distinct positions of Z and possibly the free v.
    # We drop v, whose independent fair bit contributes equally in both
    # simulations. These dimensions give one-bit majority blocks.
    d, q = 3, 7
    words = []
    for y in range(1 << (q - 2)):
        z = z_word(y, d, q)
        bits = tuple((z >> j) & 1 for j in range(d + q - 1))
        for x in product(range(2), repeat=d):
            words.append(x + bits)
    hist = Counter()
    for size in range(d + 1):
        for own in combinations(range(d), size):
            for sources in combinations(range(d + q - 1), 3):
                doubles = set(own).intersection(sources)
                if len(doubles) > 1:
                    continue
                if doubles:
                    (j,) = doubles
                    kept = [w for w in words if w[j] == w[j + d]]
                else:
                    kept = words
                free = own + tuple(d + j for j in sources if j not in doubles)
                law = Counter(tuple(w[j] for j in free) for w in kept)
                require(len(law) == 1 << len(free), "missing diagonal transcript")
                require(
                    all(
                        count * (1 << (len(free) + len(doubles))) == len(words)
                        for count in law.values()
                    ),
                    "incorrect transcript mass",
                )
                if doubles:
                    require(len(kept) * 2 == len(words), "doubled control weight")
                hist[len(doubles)] += 1
    require(all(hist[t] > 0 for t in range(2)), "missing transcript class")
    return {
        "without_repeat": hist[0],
        "one_repeat": hist[1],
        "one_repeat_agreement_fraction": "1/2",
    }


def inspect_local() -> dict:
    return {"finite_refinement": _refinement(), "edge": _edge(), "third_charge": _transcripts()}
