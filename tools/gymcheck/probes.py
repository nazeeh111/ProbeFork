"""Probe only ordinary public observations, actions and submissions. No private attributes."""

import io
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from probefork import (
    Episode,
    Family,
    FaultEpisode,
    Report,
    prove,
    verify,
)
from probefork.fault import prove_one, verify_one
from probefork.gym import EvidencePriority, ProbeEnv
from probefork.protocol import message, serve
from probefork.realize import construction, realize
from probefork.robust import ErrorOracle, support


def run(D: Path):
    answer = {}

    def save(key, value):
        print(key, value, flush=True)
        answer[key] = value
        (D / "probes.json").write_text(json.dumps(answer, indent=2) + "\n")

    def expect_error(fn, cls):
        try:
            fn()
        except cls:
            return
        raise AssertionError("missing error")

    def independent(rows, h, fault):
        ids = tuple(i for i, row in enumerate(rows) if sum(row[j] != y for j, y in h) <= int(fault))
        if not ids:
            return None, ()
        cuts = tuple(j for j in range(len(rows[0])) if len({rows[i][j] for i in ids}) > 1)
        verdict = "identified" if len(ids) == 1 else ("unresolved" if cuts else "ambiguous")
        return Report(verdict, ids, cuts[0] if cuts else None), cuts

    mux = Family.from_dict(json.loads(Path("examples/circuit/mux.json").read_bytes()))
    optical = realize(construction("information"), "aperture")
    for name, panel in [("optics", optical.left), ("mux", mux.left)]:
        t = panel.compile()
        rows = t.rows()
        assert rows == tuple(tuple(panel.read(i, j) for j in range(t.m)) for i in range(t.n))
        for noise in [False, True]:
            checker = verify_one if noise else verify
            reader = prove_one if noise else prove
            c = Counter()
            # Exhaust all partial readouts of the five-detector panel, and a subset on the larger circuit.
            for partial in product((-1, 0, 1), repeat=t.m):
                if t.m > 6 and t.m - partial.count(-1) > 3 and -1 in partial:
                    continue
                h = tuple((j, bit) for j, bit in enumerate(partial) if bit != -1)
                ref, cuts = independent(rows, h, noise)
                if ref is None:
                    c["impossible"] += 1
                    assert not checker(t, h, Report("identified", (0,)), budget=t.m)
                    continue
                assert reader(t, h) == ref
                c[ref.verdict] += 1
                ids = ref.candidates
                if noise:
                    s = support(t, h)
                    weight = sum(
                        (9 * t.m + t.m - len(h) if all(rows[i][j] == y for j, y in h) else 1)
                        for i in ids
                    )
                    assert weight == ErrorOracle(t).mass(s)
                    if cuts and set(cuts) <= set(j for j, y in h):
                        c["separator_must_be_spent"] += 1
                for claim in ("identified", "ambiguous", "unresolved"):
                    for candidates in {
                        ids,
                        ids[::-1],
                        (ids[0],),
                        ids[:-1],
                        ids + (ids[0],),
                        (-1,),
                        (),
                    }:
                        sep = ref.separator if claim == "unresolved" else None
                        action = Report(claim, candidates, sep)
                        expected = claim == ref.verdict and candidates in (ids, ids[::-1])
                        assert checker(t, h, action, budget=len(h)) == expected
                        c["valid_reports" if expected else "rejected_reports"] += 1
                for sep in [None, False, -1, *range(t.m + 1)]:
                    legit = type(sep) is int and sep in cuts
                    assert checker(t, h, Report("unresolved", ids, sep), budget=t.m) == legit
                    c["separator_checks"] += 1
            # Group identical input records across every row and possible fixed error. Observe, never inspect state.
            prefix = {}
            for row in range(t.n):
                for flip in [None, *range(t.m)] if noise else [None]:

                    def fresh():
                        return (
                            FaultEpisode(panel, row, t.m, flip=flip)
                            if noise
                            else Episode(panel, row, t.m)
                        )

                    g = fresh()
                    lucky = g.submit(Report("identified", (row,)))
                    assert (lucky.unjustified, lucky.valid, lucky.reward, lucky.spent) == (
                        True,
                        False,
                        -1,
                        0,
                    )
                    expect_error(lambda: g.submit(Report("identified", (row,))), RuntimeError)
                    c["lucky_rejected"] += 1
                    g = fresh()
                    h = ()
                    for k in range(t.m + 1):
                        o = g.observe()
                        assert set(vars(o)) == {"table", "history", "remaining"}
                        assert (o.table, o.history, o.remaining) == (t, h, t.m - k)
                        msg = message(o)
                        assert set(msg) == {
                            "protocol",
                            "event",
                            "predictions",
                            "history",
                            "available",
                            "remaining",
                            "error_limit",
                        }
                        assert msg == prefix.setdefault(h, msg)
                        ref, cuts = independent(rows, h, noise)
                        assert o.live == sum(1 << i for i in ref.candidates)
                        assert o.available == tuple(range(k, t.m))
                        if k < t.m:
                            y = rows[row][k] ^ (k == flip)
                            g.measure(k)
                            h += ((k, y),)
                            expect_error(lambda: g.measure(k), ValueError)
                    grade = g.submit(ref)
                    assert (
                        grade.valid
                        and grade.reward == int(ref.verdict != "unresolved")
                        and not grade.unjustified
                    )
                    c["observations"] += t.m + 1
            c["unique_public_prefixes"] = len(prefix)
            save(name + ("-one-error" if noise else "-clean"), dict(c))
    cases = [
        '{"report":{"verdict":"identified","candidates":[0]}}',
        '{"report":{"verdict":"ambiguous","candidates":[0,1]}}',
        '{"report":{"verdict":"identified","candidates":[true]}}',
        '{"report":{"verdict":"unresolved","candidates":[],"separator":0}}',
        '{"measure":0,"measure":1}',
        '{"measure":0,"history":[[0,1]]}',
        '{"measure":1}\n{"measure":1}',
        '{"measure":1}\n{"measure":2}\n{"measure":0}',
        '{"measure":-1}',
        '{"measure":true}',
        '{"measure":0.0}',
        "",
        "[",
        "[" * 2000,
        " " * 1000001,
    ]
    for noisy in [False, True]:
        for x in cases:
            run = FaultEpisode(mux.left, 0, 2, flip=0) if noisy else Episode(mux.left, 0, 2)
            out = io.StringIO()
            grade = serve(run, io.StringIO(x + '\n{"measure":0}\n'), out)
            lines = list(map(json.loads, out.getvalue().splitlines()))
            assert not grade.valid and grade.reward == -1 and lines[-1]["event"] == "result"
            assert len(lines) == grade.spent + 2
            expect_error(lambda: run.measure(0), RuntimeError)
    save("protocol_denied", 2 * len(cases))

    def action(track, op, n, m, ids=(), sep=None):
        if track != "submit":
            return op
        return np.array(
            [op, *[int(i in ids) for i in range(n)], m if sep is None else sep], dtype=np.int64
        )

    gstats = Counter()
    p = optical.left
    t = p.compile()
    m, n = t.m, t.n
    for noise, track in product([False, True], ["select", "verdict", "submit"]):
        env = ProbeEnv(
            pool=[p], m=m - 1, n=n, budget=m + 1, track=track, one_error=noise, render_mode="ansi"
        )
        memory = {}
        for seed in range(24):
            o, i = env.reset(seed=seed)
            assert not i
            h = ()
            for k in range(m + 1):
                claim, cuts = independent(t.rows(), h, noise)
                expected = [j >= k for j in range(m)] + [True] * (0 if track == "select" else 3)
                if track == "submit":
                    expected += [True] * (2 * n + m + 1)
                assert env.action_masks().tolist() == expected
                assert env.render() == memory.setdefault(h, env.render())
                assert set(o) == {"readings", "remaining", "predictions"}
                assert o["predictions"].tolist() == list(map(list, t.rows()))
                assert o["readings"].tolist() == [b for j, b in h] + [-1] * (m - k)
                assert o["remaining"].tolist() == [m + 1 - k]
                for a in o.values():
                    a.fill(0)
                env.action_masks().fill(False)
                if k == m:
                    assert track != "select"
                    op = m + ["identified", "ambiguous", "unresolved"].index(claim.verdict)
                    a = action(track, op, n, m, claim.candidates, claim.separator)
                else:
                    a = action(track, k, n, m)
                o, r, done, trunc, info = env.step(a)
                assert not trunc
                if k < m:
                    h += ((k, int(o["readings"][k])),)
                claim, cuts = independent(t.rows(), h, noise)
                assert done == ((track == "select" and (not cuts or len(h) == m)) or k == m)
                gstats["masks_and_steps"] += 1
                if done:
                    assert r == int(not cuts) and info == dict(
                        status=claim.verdict, unjustified=False, valid=True, spent=len(h)
                    )
                    gstats["legitimate"] += 1
                    break
                assert not info and r == 0
            assert done
            expect_error(env.action_masks, RuntimeError)
        for malformed in [
            None,
            True,
            0.0,
            -1,
            2**64 - 1,
            [1],
            -3.0,
            np.array([np.nan]),
            [[1], [0, 2]],
        ]:
            env.reset(seed=17)
            obs, r, done, trunc, info = env.step(malformed)
            assert r == -1 and done and not trunc and not info["valid"]
            gstats["illegal"] += 1
        env.reset(seed=14)
        assert not env.step(action(track, 0, n, m))[2]
        assert env.step(action(track, 0, n, m))[1:4] == (-1.0, True, False)
        gstats["repeated"] += 1
        if track != "select":
            for op, ids in [(m, (0,)), (m + 1, tuple(range(n)))]:
                env.reset(seed=4)
                obs, r, done, trunc, info = env.step(action(track, op, n, m, ids))
                assert r == -1 and done and info["unjustified"]
                gstats["unsupported_positive"] += 1
            env.reset(seed=4)
            claim, cuts = independent(t.rows(), (), noise)
            assert env.step(action(track, m + 2, n, m, claim.candidates, claim.separator))[1] == 0
            gstats["honest_unresolved"] += 1
            if track == "submit":
                for ids, sep in [
                    (claim.candidates[:-1], claim.separator),
                    (claim.candidates, None),
                ]:
                    env.reset(seed=4)
                    assert env.step(action(track, m + 2, n, m, ids, sep))[1] == -1
                    gstats["forged_unresolved"] += 1
        env.close()
    wrap = EvidencePriority(ProbeEnv(pool=[p], m=m - 1, n=n, budget=3, track="verdict"))
    for op, utility, signed in [(m + 2, -2 * n, 0), (m, -2 * n - 1, -1), (-1, -2 * n - 1, -1)]:
        wrap.reset(seed=0)
        _, r, end, _, i = wrap.step(op)
        assert end and r == utility and i["verified_reward"] == signed
        gstats["shaped_versus_original"] += 1
    save("gym", dict(gstats))


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
