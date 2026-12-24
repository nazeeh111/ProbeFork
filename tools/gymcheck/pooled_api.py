"""Pooled public joint-grading and action-mask probes, including invalid aggregate claims."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from probefork import Family, PooledEpisode, PooledOracle, Report
from probefork.pooled_gym import PooledEnv
from probefork.realize import construction, realize


def run(D: Path):
    f = realize(construction("pooled"))
    c = Counter()
    for mode, panel in [("A", f.left), ("B", f.right)]:
        t = panel.compile()
        rows = t.rows()
        for pair in [(0, 0), (1, 2), (7, 21), (23, 5)]:

            def fresh():
                return PooledEpisode(panel, pair, 9)

            trial = fresh()
            initial = trial.observe()
            assert set(vars(initial)) == {"table", "histories", "remaining"}
            exact = initial.reports()
            grade = trial.submit(exact)
            assert grade.valid and grade.reward == 0 and not grade.spent
            guessing = tuple(Report("identified", (row,)) for row in pair)
            for wrong in [
                guessing,
                (exact[0], guessing[1]),
                (guessing[0], exact[1]),
                (Report("ambiguous", tuple(range(24))), exact[1]),
            ]:
                game = fresh()
                grade = game.submit(wrong)
                assert not grade.valid and grade.unjustified and grade.reward == -1
                c["unjustified_rejected"] += 1
                try:
                    game.submit(exact)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("repeat allowed")
            for wrong in [
                (),
                (exact[0],),
                [exact[0], exact[1]],
                (exact[0], exact[1], exact[1]),
                (Report("unresolved", (0,), 0), exact[1]),
            ]:
                game = fresh()
                grade = game.submit(wrong)
                assert not grade.valid and grade.reward == -1
                c["other_rejected"] += 1
            game = fresh()
            game.measure(0, 0)
            game.measure(1, 0)
            for target in [(0, 0), (1, 0), (False, 2), (2, 0), (0, 6), (0, 1.0)]:
                try:
                    game.measure(*target)
                except ValueError:
                    pass
                else:
                    raise AssertionError(target)
                assert game.observe().remaining == 7
                c["forbidden_purchases"] += 1
        for serial, informative in product([False, True], repeat=2):
            env = PooledEnv(
                pool=[panel], serial=serial, informative=informative, render_mode="ansi"
            )
            planner = PooledOracle(t, serial=serial)
            cache = {}
            for seed in [0, 11, 16, 31, 45, 93, 149, 318, 1045, 8829, 9350]:
                rng = np.random.default_rng(seed)
                _ = rng.integers(1)
                pair = rng.integers(24, size=2).tolist()
                grid = [[-1] * 6 for _ in range(2)]
                obs, info = env.reset(seed=seed)
                assert not info
                spent = 0
                while True:
                    assert set(obs) == {"readings", "remaining", "predictions"}
                    assert obs["predictions"].tolist() == list(map(list, rows))
                    assert obs["readings"].tolist() == grid and obs["remaining"].tolist() == [
                        9 - spent
                    ]
                    assert all(env.observe().table.rows()[i] == w for i, w in enumerate(rows))
                    elig = []
                    open_devices = []
                    for d, rec in enumerate(grid):
                        candidates = [
                            row
                            for row in rows
                            if all(y == -1 or row[j] == y for j, y in enumerate(rec))
                        ]
                        varies = [len({w[j] for w in candidates}) > 1 for j in range(6)]
                        if any(varies):
                            open_devices.append(d)
                        elig.extend(varies if informative else [y == -1 for y in rec])
                    if serial:
                        elig = [ok and i // 6 == open_devices[0] for i, ok in enumerate(elig)]
                    mask = env.action_masks()
                    assert mask.tolist() == elig + [True]
                    key = tuple(grid[0] + grid[1])
                    current = (tuple(mask.tolist()), env.render())
                    assert cache.setdefault(key, current) == current
                    for x in obs.values():
                        x.fill(0)
                    mask.fill(False)
                    assert env.action_masks().tolist() == elig + [True]
                    move = planner.choose(env.observe())
                    if move is None:
                        op = 12
                    else:
                        d, j = move
                        op = d * 6 + j
                        assert elig[op] and grid[d][j] == -1
                        grid[d][j] = rows[pair[d]][j]
                        spent += 1
                    obs, r, done, trunc, info = env.step(op)
                    assert not trunc
                    assert obs["readings"].tolist() == grid and obs["remaining"].tolist() == [
                        9 - spent
                    ]
                    c["public_masks_and_steps"] += 1
                    if done:
                        possible = [
                            sum(
                                all(y == -1 or row[j] == y for j, y in enumerate(rec))
                                for row in rows
                            )
                            for rec in grid
                        ]
                        assert (
                            r == int(possible == [1, 1])
                            and info["valid"]
                            and info["spent"] == spent
                        )
                        assert spent == 9 or op == 12 or r == 1
                        c["legitimate"] += 1
                        c["certified" if r == 1 else "unresolved"] += 1
                        break
                    assert r == 0 and not info
            for invalid in [False, [1], -5, 13, 2**64 - 1, 0.2]:
                env.reset(seed=0)
                assert env.step(invalid)[1:4] == (-1.0, True, False)
                c["malformed"] += 1
            if serial:
                env.reset(seed=11)
                assert env.step(6)[1:4] == (-1.0, True, False)
                c["disallowed_switch"] += 1
            env.reset(seed=0)
            assert env.step(12)[1:4] == (0.0, True, False)
            c["early_report"] += 1
            env.reset(seed=0)
            assert not env.step(1)[2] and env.step(1)[1:4] == (-1.0, True, False)
            c["repeat"] += 1
            env.close()
    for budget in [0, 1]:
        env = PooledEnv(pool=[f.left], copies=3, budget=budget, serial=True, informative=True)
        obs, info = env.reset(seed=3)
        mask = env.action_masks().tolist()
        assert mask == [bool(budget)] * 6 + [False] * 12 + [True]
        assert env.step(0 if budget else env.submit)[1:4] == (0.0, True, False)
        c["short_limit"] += 1
    # A duplicated complete signature earns +1 for a complete ambiguity proof.
    panel = Family.from_dict(json.loads(Path("examples/circuit/mux.json").read_bytes())).left
    g = PooledEpisode(panel, (0, 3), 18)
    for j in range(9):
        for d in range(2):
            g.measure(d, j)
    reports = g.observe().reports()
    assert all(r == Report("ambiguous", (0, 3)) for r in reports)
    assert g.submit(reports).reward == 1
    c["ambiguity_certified"] += 1
    print(dict(c))
    (D / "pooled_api.json").write_text(json.dumps(c, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
