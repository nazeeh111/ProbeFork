"""Check the exchange bound independently by reserving a pure detector for last."""

from __future__ import annotations

from collections import Counter
from functools import cache
import gzip
import json

from probefork import Oracle, Table

from .devices import require
from .systems import ROLES, cases, pack


def delayed(table: Table, peer):
    """Return exact Z and a path for the new row. The added detector has index m.

    Live rows agree with the rival on the ordinary measurements so far. In
    each branch disagreeing with it, only the old problem remains. Once the
    detector is purchased neither branch is permitted any further tests.
    """
    nominal = Oracle(table)
    require(all(type(bit) is int and bit in (0, 1) for bit in peer), "invalid rival response")
    differs = tuple(
        c ^ (table.full if bit else 0) for c, bit in zip(table.columns, peer, strict=True)
    )

    @cache
    def best(live, h):
        if not live:
            return 0, ()
        if nominal.certified(live):
            return live.bit_count(), (table.m,)
        if h == 1:
            return 0, (table.m,)
        choices = []
        for j, col in enumerate(differs):
            off = live & col
            if off:
                achieved = nominal.value(h - 1, off).solved
                tail, path = best(live ^ off, h - 1)
                choices.append((achieved + tail, (j, *path)))
        # If several nominal signatures remain, some ordinary measurement separates them.
        return max(choices, key=lambda x: (x[0], -len(x[1])))

    def solve(h):
        require(type(h) is int and h > 0, "the detector needs a positive budget")
        return best(table.full, h)

    return solve


def replay(table: Table, peer, h, path):
    """Interpret the chosen branch, completing divergent branches optimally."""
    require(0 < len(path) <= h and len(path) == len(set(path)), "invalid path")
    require(table.m not in path[:-1], "premature detector")
    solver = Oracle(table)
    live = table.full
    score = 0
    for j in path:
        require(live and 0 <= j <= table.m, "test outside the model")
        if j == table.m:
            matching = 0
        else:
            c = table.columns[j]
            matching = live & (c if peer[j] else ~c)
        other = live ^ matching
        require(other != 0, "uninformative rival test")
        h -= 1
        score += solver.value(0 if j == table.m else h, other).solved
        live = matching
    require(live == 0, "rival unresolved")
    return score


def run(folder):
    with gzip.open(folder / "reference.jsonl.gz", "rt") as f:
        gold = {(r["id"], r["role"], r["budget"]): r for r in map(json.loads, f) if "sentinel" in r}
    reports = []
    counts = Counter()
    for r in cases(folder):
        if not r.get("capability"):
            continue
        for side in ROLES[r["regime"]]:
            t = Table(16, r["columns"][side])
            peer = r["peer"][side]
            blocks = sorted((b.bit_count() for b in t.blocks), reverse=True)
            solve = delayed(t, peer)
            for b in (3, 4):
                ref = gold.pop((r["id"], side, b))
                u = ref["q"][0]
                x, z = (ref["sentinel"][k] for k in ("x", "z"))
                old = ref["control"]
                require(x == max(z, old["x"]), "invalid unconstrained detector gain")
                new, path = solve(b)
                require(z == new == replay(t, peer, b, path), "late detector failed to attain Z")
                require(
                    0 <= x - z <= blocks[0] and 0 <= u - x <= blocks[0], "one-block bound failed"
                )
                require(0 <= u - z <= sum(blocks[:2]), "two-block bound failed")
                counts[r["regime"], b, x - z] += 1
                reports.append(
                    dict(
                        id=r["id"],
                        role=side,
                        budget=b,
                        blocks=blocks,
                        nominal=u,
                        x=x,
                        z=z,
                        rival_path=path,
                        required=old["z"] is None or old["z"] < z,
                    )
                )
    require(not gold, "unaccounted detector case")
    pack(folder / "late.jsonl.gz", reports)
    print(len(reports), "deferred policies", dict(sorted(counts.items())), flush=True)
    compare_fixed(folder)


def fixed_detection(table: Table, peer, h):
    """Best nominal coverage of a single batch that also certifies the peer."""
    from itertools import combinations

    require(type(h) is int and 1 <= h <= table.m + 1, "bad batch size")
    require(len(peer) == table.m and set(peer) <= {0, 1}, "invalid peer")
    words = [sum(x << j for j, x in enumerate(row)) for row in table.rows()]
    # The one set bit at location m occurs solely on the extra row.
    rival = sum(x << j for j, x in enumerate(peer)) | (1 << table.m)
    best = -1
    witness = None
    for js in combinations(range(table.m + 1), h):
        mask = sum(1 << j for j in js)
        support = [w & mask for w in words]
        if rival & mask in support:
            continue
        seen = {}
        for w, s in zip(words, support, strict=True):
            if seen.setdefault(s, w) != w:
                seen[s] = None
        solved = sum(seen[s] is not None for s in support)
        if solved > best:
            best, witness = solved, js
    require(witness is not None, "missing fixed detector batch")
    return best, witness


def compare_fixed(folder):
    with gzip.open(folder / "reference.jsonl.gz", "rt") as f:
        gold = {(r["id"], r["role"], r["budget"]): r for r in map(json.loads, f) if "sentinel" in r}
    reports = []
    for r in cases(folder):
        if not r.get("capability"):
            continue
        for side in ROLES[r["regime"]]:
            t = Table(16, r["columns"][side])
            peer = r["peer"][side]
            solver = Oracle(t)
            for h in (3, 4):
                ref = gold.pop((r["id"], side, h))
                value, subset = fixed_detection(t, peer, h)
                forced = solver.fixed(h - 1)[0]
                z = ref["sentinel"]["z"]
                necessary = ref["minimum"] is None or ref["minimum"] > h
                require(forced <= value <= z, "batch score inconsistent")
                require(
                    not necessary or (value == forced and t.m in subset),
                    "missing required detector",
                )
                reports.append(
                    dict(
                        id=r["id"],
                        role=side,
                        budget=h,
                        necessary=necessary,
                        indistinguishable=ref["minimum"] is None,
                        fixed=value,
                        tests=subset,
                        forced_first=ref["forced"],
                        adaptive=z,
                        fixed_with_detector=forced,
                    )
                )
    require(not gold, "missing fixed comparison")
    pack(folder / "detection_batches.jsonl.gz", reports)
    print(len(reports), "fixed detector batches", flush=True)
