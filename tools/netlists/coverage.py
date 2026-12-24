"""Exact protected-rival sensitivity versus nominal resolution. See COVERAGE.md."""

from __future__ import annotations

import gzip
import json

from probefork import Oracle, Table

from .devices import PEER, require
from .systems import ROLES, cases, pack


def compatible(root, matches):
    """All survivor sets on the rival branch indexed by purchased subset."""
    result = [root]
    for c in matches:
        result += [x & c for x in result]
    return result


def efficient(points):
    """Keep one deterministic witness per nondominated (errors, successes) pair."""
    best = -1
    result = []
    for risk, negative, path in sorted(points):
        if -negative > best:
            best = -negative
            result.append(dict(false_rivals=risk, nominal=best, path=path))
    return result


def solve(table, peer, omitted, alarms):
    """The same off-path optima serve both detectors. See COVERAGE.md."""
    n = table.m
    sensor = 1 << n
    count = len(omitted)
    require(len(peer) == n and all(v in (0, 1) for v in peer), "invalid rival")
    require(all(type(w) is int and 0 <= w < sensor for w in omitted), "invalid omitted function")
    require(
        len(alarms) == len(set(alarms)) and all(0 <= i < count for i in alarms), "invalid alarm"
    )
    rival = sum(x << i for i, x in enumerate(peer))
    agree = [c if bit else table.full ^ c for bit, c in zip(peer, table.columns, strict=True)]
    original = compatible(table.full, [*agree, 0])
    external = [
        sum((w >> j & 1 == bit) << i for i, w in enumerate(omitted)) for j, bit in enumerate(peer)
    ]
    extra = compatible((1 << count) - 1, [*external, sum(1 << i for i in alarms)])
    ties = [i for i in alarms if omitted[i] == rival]
    require(extra[-1].bit_count() == len(ties), "wrong full collision count")
    oracle = Oracle(table)

    def solve_budget(h):
        require(type(h) is int and 1 <= h <= n + 1, "unsupported detector budget")
        paths = {0: (0, ())}
        old, new = [], []
        for subset in range(1, 2 * sensor):
            depth = subset.bit_count()
            if depth > h:
                continue
            options = []
            for j in range(n + 1):
                if not subset >> j & 1:
                    continue
                prior = subset ^ (1 << j)
                off = original[prior] ^ original[subset]
                gain = oracle.value(h - depth, off).solved if off else 0
                successes, actions = paths[prior]
                options.append((successes + gain, (*actions, j)))
            score, sequence = paths[subset] = max(options, key=lambda x: x[0])
            if not original[subset]:
                fault_count = extra[subset].bit_count()
                old.append((fault_count, -score, sequence))
                new.append((0 if subset & sensor else fault_count, -score, sequence))
        a, b = efficient(old), efficient(new)
        require(
            b[0]["false_rivals"] == 0 and a[-1]["nominal"] == b[-1]["nominal"],
            "nominal decision problem unexpectedly changed",
        )
        require(
            len(b) == 1
            and any(n in path and -negative == a[-1]["nominal"] for _, negative, path in new),
            "global detector substitution failed",
        )
        require(a[0]["false_rivals"] >= len(ties), "lost unavoidable confusion")
        out = dict(single=a, nonlinear=b)
        return out, paths, original, extra

    return solve_budget


def verify_policies(scores, data, position, guard, shift, h):
    """Cross-check every deployed guarded policy against its exact prefix bounds."""
    import numpy as np
    from .tables import first

    _, plans, original, extra = scores
    prefix = np.asarray(guard["prefix"], np.int32)
    t = data["traces"][:, position]
    order = t[np.arange(len(t)), first(prefix)].astype(np.int32)
    used = np.arange(h)[None, :] < (np.asarray(guard["rival_tests"]) - 1)[:, None]
    mask = np.where(used, 1 << order.clip(min=0), 0).sum(1) | 128
    require(np.array_equal([original[s ^ 128] for s in mask], prefix), "recorded prefix differs")
    target = data["cell"][position]
    on = (prefix[:, None] >> np.arange(16)) & 1
    actual = np.where(on, prefix[:, None], data["live"][:, position])
    nominal = (actual == target).sum(1)
    require((nominal <= [plans[s][0] for s in mask]).all(), "exceeded the coverage bound")
    require([extra[s].bit_count() for s in mask] == shift["attributed"], "wrong error count")


def run(folder):
    from .tables import read_archive

    def records(name):
        with gzip.open(folder / f"{name}.jsonl.gz", "rt") as f:
            return list(map(json.loads, f))

    ambient = {r["id"]: r["words"] for r in records("expanded")}
    alerts = {r["id"]: r["alarms"] for r in records("alarms")}
    ref = {
        (r["id"] + "/" + r["role"], r["budget"]): r["sentinel"]["z"]
        for r in records("reference")
        if "sentinel" in r
    }
    guard = {(r["id"], r["budget"]): r for r in records("guard")}
    shift = {(r["id"], r["budget"]): r for r in records("shift")}
    results = []
    sources = list(cases(folder))
    for design in PEER:
        archives = {b: read_archive(folder / f"{design}-{b}.npz") for b in (3, 4)}
        systems = [(r, s) for r in sources if r["design"] == design for s in ROLES[r["regime"]]]
        for position, (r, s) in enumerate(systems):
            if r["id"] not in alerts:
                continue
            key = r["id"] + "/" + s
            words = ambient[key]
            absent = sorted(set(range(len(words))).difference(r["groups"]))
            rivals = alerts[r["id"]]
            peer = r["peer"][s]
            table = Table(16, r["columns"][s])
            y = sum(bit << j for j, bit in enumerate(peer))
            tied = [i for i in rivals if words[i] == y]
            compute = solve(
                table, peer, [words[i] for i in absent], [absent.index(i) for i in rivals]
            )
            for h, data in archives.items():
                answer = compute(h)
                require(key == data["ids"][position], "different installed system")
                require(
                    answer[0]["single"][-1]["nominal"] == ref.pop((key, h)),
                    "ordinary and protected nominal optima differ",
                )
                verify_policies(answer, data, position, guard.pop((key, h)), shift.pop((key, h)), h)
                results.append(
                    dict(
                        id=key,
                        regime=r["regime"],
                        budget=h,
                        design=design,
                        outside=len(absent),
                        permanent=tied,
                        **answer[0],
                    )
                )
        print(design, len(results), "coverage frontiers so far", flush=True)
    require(not ref and not guard and not shift, "unverified detector problem")
    pack(folder / "coverage.jsonl.gz", results)
    print(len(results), "optimal frontiers and all guarded controllers checked", flush=True)
