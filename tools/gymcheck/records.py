"""Independent per-action and score reconstruction using the numeric release inputs."""

import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from probefork import generate
from probefork.gym import ProbeEnv
from probefork.realize import construction, realize


def run(D: Path):
    data = {}

    def log(k, d):
        print(k, json.dumps(d), flush=True)
        data[k] = d
        (D / "records.json").write_text(json.dumps(data, indent=2) + "\n")

    def panel_rows(panel):
        t = panel.compile()
        result = tuple(tuple(panel.read(i, j) for j in range(t.m)) for i in range(t.n))
        assert result == t.rows()
        return result

    def best(words, serial):
        # Finite score on the full ordered product without game compression or oracle imports.
        n = len(words)
        cols = [sum(row[j] << i for i, row in enumerate(words)) for j in range(len(words[0]))]

        @cache
        def go(a, b, h):
            if a.bit_count() == b.bit_count() == 1:
                return 1
            if not h:
                return 0
            m = 0
            if a.bit_count() > 1:
                for col in cols:
                    bit = col & a
                    if bit and bit != a:
                        m = max(m, go(bit, b, h - 1) + go(a ^ bit, b, h - 1))
            if b.bit_count() > 1 and (not serial or a.bit_count() == 1):
                for col in cols:
                    bit = col & b
                    if bit and bit != b:
                        m = max(m, go(a, bit, h - 1) + go(a, b ^ bit, h - 1))
            return m

        result = go(2**n - 1, 2**n - 1, 9)
        go.cache_clear()
        return result

    family = realize(construction("pooled"))
    panels = {"A": family.left, "B": family.right}
    rows = {arm: panel_rows(panel) for arm, panel in panels.items()}
    assert all(len(set(t)) == 24 and len(t[0]) == 6 for t in rows.values())
    for q in range(24):
        assert rows["A"][q][:-1] == rows["B"][q][:-1]
    opts = {
        f"{arm}-{schedule}": best(words, schedule == "serial")
        for arm, words in rows.items()
        for schedule in ["serial", "switching"]
    }
    assert opts == {"A-serial": 364, "B-serial": 360, "A-switching": 390, "B-switching": 384}
    log("pair_optima", opts)
    base = Path("results/pooled-ppo")
    evidence = json.loads((base / "evidence.json").read_text())
    replayed = json.loads((D / "check_pooled_ppo.json").read_text())
    assert sorted(replayed, key=lambda r: (r["seed"], r["serial"])) == evidence
    # Work from measured words and true ordered pairs. Keep counts and recovered certificates.
    allpairs = 0
    for folder in sorted(base.glob("*-*")):
        report = json.loads((folder / "summary.json").read_text())
        schedule, seed = folder.name.split("-")
        assert (
            report["steps"] == 4096
            and report["seed"] == int(seed)
            and report["serial"] == (schedule == "serial")
        )
        ev = next(r for r in evidence if r["seed"] == int(seed) and r["serial"] == report["serial"])
        metrics = {}
        train = np.load(folder / "training.npz", allow_pickle=False)["stream"]
        # Gym resets from a seeded RNG. Reconstruct the actual two hidden training draws and bits.
        rng = np.random.default_rng(int(seed))
        done = True
        starts = 0
        for op, y, reward, ended in train.tolist():
            if done:
                assert int(rng.integers(1)) == 0
                pair = rng.integers(24, size=2)
                starts += 1
            if op == 12:
                assert y == -1
            else:
                device, j = divmod(op, 6)
                assert rows["A"][pair[device]][j] == y
            done = bool(ended)
        assert starts == ev["training"]["completed"] + int(not done)
        metrics.update(training=ev["training"], regenerated_training_draws=starts)
        trained = {}
        for arm, t in rows.items():
            assert report["arms"][arm]["optimal"] == opts[arm + "-" + schedule]
            counts = []
            for stage in ["initial", "entropy", "trained"]:
                f = np.load(folder / f"{arm}-{stage}.npz", allow_pickle=False)
                seq = f["actions"].tolist()
                success = f["success"].tolist()
                costs = f["spent"].tolist()
                readings = f["readings"].tolist()
                assert len(seq) == len(success) == len(costs) == len(readings) == 576
                detector5 = 0
                memory = {}
                for i, ops in enumerate(seq):
                    pair = divmod(i, 24)
                    candidates = [list(range(24)), list(range(24))]
                    grid = [[-1] * 6 for _ in range(2)]
                    ended = False
                    spent = 0
                    for op in ops:
                        if ended:
                            assert op == -1
                            continue
                        key = tuple(grid[0] + grid[1])
                        assert memory.setdefault(key, op) == op
                        if op == 12:
                            ended = True
                            continue
                        assert 0 <= op < 12
                        d, j = divmod(op, 6)
                        if schedule == "serial":
                            assert d == int(len(candidates[0]) == 1)
                        y = t[pair[d]][j]
                        assert grid[d][j] == -1
                        grid[d][j] = y
                        spent += 1
                        kept = [q for q in candidates[d] if t[q][j] == y]
                        assert kept and len(kept) < len(candidates[d])
                        candidates[d] = kept
                        ended = spent == 9 or all(len(ids) == 1 for ids in candidates)
                    assert ended and grid == readings[i] and spent == costs[i]
                    assert (candidates == [[pair[0]], [pair[1]]]) == success[i]
                    detector5 += int(5 in ops or 11 in ops)
                    allpairs += 1
                assert ev[arm][stage]["distinct_inputs"] == len(memory)
                assert report["arms"][arm][stage] == dict(
                    solved=sum(success), cases=576, purchases=sum(costs)
                )
                counts.append(sum(success))
                if stage == "trained":
                    assert detector5 == 576
                    trained[arm] = seq, success
            assert counts[0] < counts[2] < counts[1] == 300
            metrics[arm] = dict(
                initial=counts[0], trained=counts[2], entropy=counts[1], trained_uses_5=detector5
            )
        x, y = trained["A"], trained["B"]
        diffs = [k for k, (a, b) in enumerate(zip(x[0], y[0])) if a != b]
        losses = [k for k, (a, b) in enumerate(zip(x[1], y[1])) if a and not b]
        gains = [k for k, (a, b) in enumerate(zip(x[1], y[1])) if not a and b]
        assert (len(diffs), len(losses), len(gains)) == (
            (48, 6, 6) if folder.name == "switching-61" else (0, 0, 0)
        )
        metrics.update(changed_sequences=len(diffs), losses=losses, gains=gains)
        log(folder.name, metrics)
    log("total_deployments", allpairs)

    # Explicitly recalculate every verdict reward and verify the full Gymnasium path.
    def pool(start, size):
        result = []
        for seed in range(start, start + size):
            f = generate(seed, n=16, m=6)
            result.extend([f.left, f.right, f.control])
        return result

    train = pool(710000, 32)
    test = pool(720000, 16)
    tr = {p.compile().rows() for p in train}
    te = [panel_rows(p) for p in test]
    assert not (set(te) & tr)
    log(
        "single_pool",
        dict(train_unique=len(tr), eval_unique=len(set(te)), exact_overlap=len(set(te) & tr)),
    )
    env = ProbeEnv(pool=test, track="verdict")
    rollouts = json.loads(Path("results/sb3/rollouts.json").read_text())
    assert rollouts["seed"] == 37 and rollouts["steps"] == 8192
    for stage in ["before", "after"]:
        c = Counter()
        counts = set()
        shown = set()
        inputs = {}
        r = rollouts[stage]
        assert [row["seed"] for row in r] == list(range(90000, 90192))
        for row in r:
            seed = row["seed"]
            rng = np.random.default_rng(seed)
            p, q = int(rng.integers(48)), int(rng.integers(16))
            counts.add((p, q))
            shown.add(p)
            ob, info = env.reset(seed=seed)
            assert not info and ob["predictions"].tolist() == list(map(list, te[p]))
            readings = [-1] * 7
            words = te[p]
            for k, op in enumerate(row["actions"]):
                assert inputs.setdefault((p, tuple(readings)), op) == op
                assert (
                    env.action_masks().tolist() == [r < 0 and k < 3 for r in readings] + [True] * 3
                )
                assert env.action_masks()[op]
                ob, rew, fin, trunc, info = env.step(op)
                assert not trunc
                if op < 7:
                    assert not fin and not info and not rew and readings[op] == -1 and k < 3
                    readings[op] = words[q][op]
                    assert ob["readings"].tolist() == readings
                    continue
                assert fin and k + 1 == len(row["actions"])
                viable = [
                    w for w in words if all(y == -1 or y == w[j] for j, y in enumerate(readings))
                ]
                truth = (
                    "identified"
                    if len(viable) == 1
                    else "ambiguous"
                    if len(set(viable)) == 1
                    else "unresolved"
                )
                verdict = ["identified", "ambiguous", "unresolved"][op - 7]
                valid = truth == verdict
                grade = int(truth != "unresolved") if valid else -1
                unjustified = not valid and verdict != "unresolved"
                assert row["reward"] == grade == rew
                assert (
                    row["spent"] == k
                    and row["valid"] == valid
                    and row["status"] == verdict
                    and row["unjustified"] == unjustified
                )
                assert info == dict(valid=valid, status=verdict, spent=k, unjustified=unjustified)
                c["spent"] += k
                c["unjustified"] += int(unjustified)
                c["return"] += grade
                c["valid"] += int(valid)
                c[str(grade)] += 1
                c["immediate_refusal"] += int(not k and verdict == "unresolved")
            assert fin
        log(
            "single_" + stage,
            dict(
                c, panels=len(shown), unique_pairs=len(counts), inputs=len(inputs), rollouts=len(r)
            ),
        )
    print("Finished")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    run(Path(sys.argv[1]))
