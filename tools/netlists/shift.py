"""Detector substitution on held-out full-function classes. See SHIFT.md."""

from __future__ import annotations

from dataclasses import asdict
import gzip
import json
import struct

import numpy as np

from probefork import Table, prove, verify

from .controller import LastCheck
from .devices import PEER, require
from .readout import PAIRS
from .systems import COUNTS, ROLES, cases, pack, save
from .tables import SEEDS, average, first, groups, read_archive, save_rows


def reach(paths, columns, peer, words):
    """Play every omitted function through every guarded policy for one menu."""
    k, n, b = paths.shape
    rows = np.arange(k)[:, None]
    columns = np.asarray(columns, np.int32)
    peer = np.asarray(peer, np.int32)
    full = (1 << n) - 1
    live = np.full((k, len(words)), full, np.int32)
    compatible = np.ones_like(live, bool)
    done = np.zeros_like(compatible)
    check = done.copy()
    for j in range(b):
        a = paths[rows, first(live), j]
        detector = (~done) & compatible & ((a < 0) | (j == b - 1))
        ordinary = (~done) & (~detector) & (a >= 0)
        bit = (words[None, :] >> a.clip(min=0)) & 1
        col = columns[a]
        retained = live & np.where(bit, col, full ^ col)
        require(
            not (ordinary & ((retained == 0) | (retained == live))).any(),
            "invalid splitting action",
        )
        live = np.where(ordinary, retained, live)
        compatible &= ~ordinary | (peer[a] == bit)
        check |= detector
        done |= ~ordinary
    return check


def exposure(paths, columns, peer, words, guard):
    """An independent static criterion uses only the prior 17-row experiment."""
    k, n, b = paths.shape
    rep = first(np.asarray(guard["prefix"], np.int32))
    trace = paths[np.arange(k), rep].astype(np.int32)
    length = np.asarray(guard["rival_tests"]) - 1
    buy = np.arange(b)[None, :] < length[:, None]
    require(not (buy & (trace < 0)).any(), "premature rival stop")
    used = np.where(buy, 1 << trace.clip(min=0), 0).sum(1)
    rival = sum(v << j for j, v in enumerate(peer))
    via_prefix = ((rival ^ words)[None, :] & used[:, None]) == 0
    via_rollout = reach(paths, columns, peer, words)
    require(np.array_equal(via_prefix, via_rollout), "prefix and direct guard disagree")
    return via_rollout, trace, length


def counterexample(folder, rows, row, side, g, actions):
    """Re-read a force vector directly from each of two raw RTL passes."""
    d = row["design"]
    meta = json.loads((folder / f"{d}.json").read_text())
    f = meta["classes"][g]["aliases"][0]
    keys = sorted(
        (x["signal"], x["stuck"])
        for cls in meta["classes"]
        for x in cls["aliases"]
        if x["signal"] != "healthy"
    )
    pos = keys.index((f["signal"], f["stuck"]))

    def outputs(kind, vectors):
        body = gzip.decompress((folder / f"{d}.{kind}.gz").read_bytes())
        k = len(vectors)
        require(len(body) == 4 * k * len(keys), "inconsistent physical force stream")
        return dict(zip(vectors, struct.unpack_from(f"<{k}I", body, 4 * k * pos), strict=True))

    vs = sorted(
        {v for r in rows if r["design"] == d for m in r["measurements"].values() for _, v, _ in m}
    )
    ordinary = outputs("sweep", vs)
    sensor = outputs("detectors", json.loads((folder / "detectors.json").read_text())[d]["inputs"])
    peer = row["peer"][side]
    hist = ()
    readings = []
    for j in actions:
        mask, stamp, inv = row["measurements"][side][j]
        answer = ((ordinary[stamp] & mask).bit_count() & 1) ^ inv
        require(peer[j] == answer, "fault diverged before the check")
        hist += ((j, answer),)
        readings.append(dict(test=j, stimulus=stamp, word=ordinary[stamp], answer=answer))
    cap = row["capability"]
    diag, _, wanted = PAIRS[d]
    base = cap["bit"]
    a = (sensor[cap["sentinel"]] >> cap["pin"]) & 1
    alt = base ^ int((sensor[diag] & 3) == wanted)
    require(a != base and alt == base, "wrong detector challenge")
    table = LastCheck(Table(16, row["columns"][side]), peer, base).augmented

    def report(bit):
        track = (*hist, (7, bit))
        answer = prove(table, track)
        require(verify(table, track, answer, budget=len(track)), "invalid rival diagnosis")
        return asdict(answer)

    before, after = report(a), report(alt)
    require(before["candidates"] == (16,) and 16 not in after["candidates"], "wrong attribution")
    return dict(
        id=row["id"] + "/" + side,
        group=g,
        actual=f,
        prefix=readings,
        detector=cap,
        detector_word=sensor[cap["sentinel"]],
        detector_report=before,
        two_pin_input=diag,
        two_pin_word=sensor[diag],
        two_pin_report=after,
    )


def run(folder):
    def load(kind):
        with gzip.open(folder / f"{kind}.jsonl.gz", "rt") as stream:
            return list(map(json.loads, stream))

    ambient = {r["id"]: r["words"] for r in load("expanded")}
    sensors = {r["id"]: r for r in load("alarms")}
    guards = {(r["id"], r["budget"]): r for r in load("guard")}
    source = list(cases(folder))
    evidence, report, examples = [], [], {}
    rates = {}
    for d in PEER:
        tasks = [(r, arm) for r in source if r["design"] == d for arm in ROLES[r["regime"]]]
        examples[d] = None
        for budget in (3, 4):
            data = read_archive(folder / f"{d}-{budget}.npz")
            roster = groups(data["names"].tolist())
            chosen = data["names"].tolist().index("smol:101")
            bins = {mode: [] for mode in COUNTS}
            for j, (r, arm) in enumerate(tasks):
                if not r["capability"]:
                    continue
                key = r["id"] + "/" + arm
                require(data["ids"][j] == key, "mismatched support")
                meta = sensors[r["id"]]
                ids = sorted(set(range(len(ambient[key]))).difference(r["groups"]))
                count = len(ids)
                require(
                    count == meta["outside"] and set(meta["alarms"]) <= set(ids),
                    "wrong unseen support",
                )
                words = np.asarray([ambient[key][g] for g in ids], np.int32)
                seen, path, length = exposure(
                    data["traces"][:, j],
                    r["columns"][arm],
                    r["peer"][arm],
                    words,
                    guards.pop((key, budget)),
                )
                triggers = np.isin(ids, meta["alarms"])
                errors = seen & triggers[None, :]
                if examples[d] is None and errors[chosen].any():
                    g = ids[int(np.flatnonzero(errors[chosen])[0])]
                    actions = path[chosen, : length[chosen]].tolist()
                    examples[d] = dict(
                        policy="smol:101",
                        budget=budget,
                        **counterexample(folder, source, r, arm, g, actions),
                    )
                bins[r["regime"]].append(
                    dict(
                        unconditional=np.full(len(path), triggers.mean()),
                        reached=seen.mean(1),
                        false_rival=errors.mean(1),
                        vulnerable=errors.any(1).astype(float),
                    )
                )
                evidence.append(
                    dict(
                        id=key,
                        budget=budget,
                        outside=count,
                        activated=seen.sum(1).tolist(),
                        attributed=errors.sum(1).tolist(),
                    )
                )
            for regime, batch in bins.items():
                rates[d, regime, budget] = average(batch)
        print(d, len(evidence), "menu-budget cases challenged so far", flush=True)
    require(not guards and len(evidence) == 1018, "missing deployment")
    rng = np.random.default_rng(81281)
    bootstrap = rng.integers(len(SEEDS), size=(10_000, len(SEEDS)))
    for d in (*PEER, "all"):
        for regime in COUNTS:
            for h in (3, 4, "avg"):
                key = d, regime, h
                if d == "all":
                    rates[key] = average([rates[n, regime, h] for n in PEER])
                elif h == "avg":
                    rates[key] = average([rates[d, regime, b] for b in (3, 4)])
                for label, idx in roster.items():
                    values = rates[key]
                    row = {k: f"{v[idx].mean():.12g}" for k, v in values.items()}
                    lo = hi = ""
                    if d == "all" and h == "avg" and len(idx) > 1:
                        endpoints = np.quantile(
                            values["false_rival"][idx][bootstrap].mean(1), [0.025, 0.975]
                        )
                        lo, hi = [f"{e:.12g}" for e in endpoints]
                    report.append(
                        dict(design=d, regime=regime, budget=h, policy=label, **row, lo=lo, hi=hi)
                    )
    pack(folder / "shift.jsonl.gz", evidence)
    save(folder / "counterexamples.json", examples)
    save_rows(folder / "shift.csv", report)
