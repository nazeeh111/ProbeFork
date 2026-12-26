"""Draw matched pairs from two exact censuses and a seven-test challenge."""

from __future__ import annotations

from bisect import bisect_right
from functools import cache
from gzip import decompress
from importlib.resources import files
from itertools import accumulate
from random import Random

from .core import Panel, Table
from .generate import Family
from .realize import _control, _decode, realize

SIZES = (12, 14, 16, 18, 20)
NAMED_SIZES = (26, 28, 30, 32, 34)


@cache
def _records():
    raw = decompress(files("probefork").joinpath("data", "strict.tsv.gz").read_bytes())
    rows = tuple(tuple(map(int, row.split())) for row in raw.splitlines())
    if len(rows) != 3338 or sum(w for _, w, _, _ in rows) != 356352:
        raise ValueError("incomplete five-test census")
    return rows


@cache
def _distribution(n):
    pool = [(w, a, b) for k, w, a, b in _records() if n == k or n is None]
    return tuple(accumulate(w for w, _, _ in pool)), tuple((a, b) for _, a, b in pool)


def _joint(a, b):
    x, y = _decode(5, a), _decode(5, b)
    if x.n != y.n or x.columns[:-1] != y.columns[:-1]:
        raise ValueError("incompatible response supports")
    return Table(x.n, (*x.columns, y.columns[-1], _control(x)))


def profile_pair(seed: int, *, n: int | None = 16, domain: str = "circuit") -> Family:
    """Pick an exact matched representative, then randomize its presentation.

    With n=None sample across sizes using census multiplicities. With n
    fixed condition on that size. A common permutation of roles, candidates,
    tests and test polarities prevents a fixed ordering convention. All five
    tests have distinct, nonconstant cuts. The two upgrades strictly refine the
    same old partition and have disjoint sets of optimal first tests at budget
    three. All indexed fixed profiles and labeled laws through pairs agree.
    Which cases are identified by each batch can differ between instruments.

    This finite challenge is selected for disagreement. It is not a fresh
    population of independently sampled physical systems.
    """
    if n is not None and (type(n) is not int or n not in SIZES):
        raise ValueError("use 12, 14, 16, 18, 20 rows, or None for the full population")
    if domain not in ("optics", "circuit"):
        raise ValueError("expected optics or circuit")
    rng = Random(seed)
    weights, choices = _distribution(n)
    a, b = choices[bisect_right(weights, rng.randrange(weights[-1]))]
    if rng.getrandbits(1):
        a, b = b, a
    return _present(_joint(a, b), rng, domain)


@cache
def _named_records():
    data = decompress(files("probefork").joinpath("data", "named.tsv.gz").read_bytes())
    items = tuple(tuple(map(int, line.split())) for line in data.splitlines())
    if len(items) != 150 or sum(t[1] for t in items) != 1520640 or any(len(t) != 10 for t in items):
        raise ValueError("incomplete six-test census")
    return items


def named_pair(seed: int, *, n: int | None = 30, domain: str = "circuit") -> Family:
    """Sample a six-test pair preserving the identities of all fixed diagnoses.

    The scored population counts ordered support pairs. One valid naming of
    each pair is supplied. The changed detector, case order, test polarities
    and arm order are randomized for presentation. The two optimal counts
    agree at three purchases, but no first purchase is optimal on both.
    With n=None, mix sizes using their full census multiplicities.
    """
    if n is not None and (type(n) is not int or n not in NAMED_SIZES):
        raise ValueError("use 26, 28, 30, 32, 34 rows, or None for all six-test pairs")
    if domain not in ("circuit", "optics"):
        raise ValueError("expected circuit or optics")
    rng = Random(seed)
    rows = [r for r in _named_records() if n is None or r[0] == n]
    limits = tuple(accumulate(r[1] for r in rows))
    size, _, *cols = rows[bisect_right(limits, rng.randrange(limits[-1]))]
    if rng.getrandbits(1):
        cols[-3], cols[-2] = cols[-2], cols[-3]
    return _present(Table(size, tuple(cols)), rng, domain)


@cache
def _seven_records():
    raw = decompress(files("probefork").joinpath("data", "seven.tsv.gz").read_bytes())
    items = tuple(tuple(map(int, line.split())) for line in raw.splitlines())
    if len(items) != 192 or any(len(t) != 14 for t in items) or sum(
        t[3] == t[4] for t in items
    ) != 96:
        raise ValueError("incomplete seven-test challenge")
    return items


def seven_pair(seed: int, *, subset: str = "all", domain: str = "circuit") -> Family:
    """Sample a 34-name, seven-test pair with incompatible optimal openings.

    All 128 fixed batches agree on which names they isolate. Select
    'equal' or 'different' to specify whether the optimal adaptive counts
    at budget three coincide. Both strata contain 96 designed examples.
    This finite sample was selected by rejection and is not a census.
    """
    if domain not in ("circuit", "optics") or subset not in ("equal", "different", "all"):
        raise ValueError("use circuit or optics and all, equal or different")
    rng = Random(seed)
    pool = [r for r in _seven_records() if subset == "all" or
            ((r[3] == r[4]) == (subset == "equal"))]
    columns = list(rng.choice(pool)[5:])
    if rng.getrandbits(1):
        columns[-3], columns[-2] = columns[-2], columns[-3]
    return _present(Table(34, columns), rng, domain)


def _present(joint, rng, domain):
    family = realize(joint, "aperture" if domain == "optics" else "circuit")
    rows = list(range(joint.n))
    order = list(range(joint.m - 2))
    rng.shuffle(rows)
    rng.shuffle(order)
    flip = [rng.getrandbits(1) for _ in order]

    def arrange(panel):
        p = panel.as_dict()
        p["hypotheses"] = [p["hypotheses"][i] for i in rows]
        used = [j for j in order if j < len(p["probes"])]
        p["invert"] = [p["invert"][j] ^ flip[j] for j in used]
        p["probes"] = [p["probes"][j] for j in used]
        return Panel.from_dict(p)

    result = Family(
        *(arrange(p) for p in (family.base, family.left, family.right, family.control)),
        slot=order.index(joint.m - 3),
    )
    result.check()
    return result
