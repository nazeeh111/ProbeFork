"""Replay the public priorities and check the certificate statistic independently."""

from itertools import permutations
from pathlib import Path
import shutil

import pytest

from probefork import BindingSelector, Oracle, Table, batch_cells, batch_openings, verify
from probefork.core import Observation
from probefork.profiles import _records
from probefork.realize import _decode

ROOT = Path(__file__).resolve().parents[1]


def cases():
    return [_decode(5, x) for n, _, x, _ in _records() if n == 16][:6]


def test_closed_form_and_fixed_triples_by_literal_candidates():
    for t in cases():
        assert batch_openings(t) == tuple(v.solved for v in Oracle(t).q(3))
        rows = t.rows()
        for first, second in permutations(range(t.m), 2):
            data = batch_cells(t, first, second)
            for i in range(4):
                keep = [r for r in rows if 2*r[first]+r[second] == i]
                wins = [sum(sum(r[later] == answer for r in keep) == 1 for answer in (0, 1))
                        for later in range(t.m) if later not in (first, second)]
                assert data.mass[i] == len(keep)
                assert data.hits[i] == sum(wins)
                assert data.best_final()[i] == max(wins)
    tied = Table(5, (1, 2, 3))
    for func in (BindingSelector, batch_openings):
        with pytest.raises(ValueError):
            func(tied)
    with pytest.raises(ValueError):
        batch_cells(t, 1, 1)
    with pytest.raises(ValueError):
        BindingSelector(t, view="hidden")


def test_selector_uses_observable_history_only():
    t = cases()[0]
    for view in ("joint", "marginal", "total"):
        agent = BindingSelector(t, view)
        decisions = {}
        for row in range(t.n):
            h = ()
            while True:
                obs = Observation(t, h, 3-len(h))
                reply = agent(obs)
                assert decisions.setdefault(h, reply) == reply
                if type(reply) is not int:
                    assert row in reply.candidates and verify(t, h, reply, budget=3)
                    break
                assert reply in t.splitters(obs.live)
                h += ((reply, t.read(row, reply)),)
        with pytest.raises(ValueError):
            agent(Observation(t, (), 4))


@pytest.mark.skipif(shutil.which("c++") is None, reason="requires C++17")
def test_every_priority_on_training_examples():
    np = pytest.importorskip("numpy", minversion="2")
    from experiments.binding.data import Population, project
    from experiments.binding.scoring import Game, build, tied

    tables = cases()[:2]
    bits = np.array([t.rows() for t in tables], np.uint8)
    game = Game(Population(np.array([0]), np.ones(1), bits), project(bits), build())
    game.compare()
    random = [tied(np.zeros_like(m), m) for m in game.legal]
    raw = game.run(game.picks[random[0]], *random[1:])
    for i, t in enumerate(tables):
        for p, order in enumerate(permutations(range(t.m))):
            won = cost = 0
            for row in range(t.n):
                live = t.full
                for _ in range(3):
                    j = next((k for k in order if k in t.splitters(live)), None)
                    if j is None:
                        break
                    cost += 1
                    column = t.columns[j]
                    live &= column if t.read(row, j) else ~column
                won += int(live.bit_count() == 1)
            assert tuple(raw[i, p]) == (order[0], won, cost)
    bad = random[1].copy()
    bad[:, :, :] = 0
    with pytest.raises(ValueError, match="illegal tree"):
        game.run(game.picks[random[0]], bad, random[2])


def test_all_stages_of_the_frozen_model_against_float64():
    np = pytest.importorskip("numpy", minversion="2")
    torch = pytest.importorskip("torch")
    from experiments.binding import data, policy
    from experiments.binding.evaluate import rounded
    import json

    weights = json.loads((ROOT / "probefork/data/binding.json").read_bytes())
    model = policy.make(233)
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float64)
                           for k, v in weights["parameters"].items()})
    arr = cases()
    counts = data.project(np.array([t.rows() for t in arr], dtype=np.uint8))
    for view in data.VIEWS:
        with torch.no_grad():
            head, mid, end = map(rounded, model(policy.encode(counts, view)))
        for i, table in enumerate(arr):
            policy_cpu = BindingSelector(table, view)
            assert policy_cpu.logits(table.full, 3) == tuple(head[i])
            for j, k in permutations(range(table.m), 2):
                for b in (0, 1):
                    path = ((j, b),)
                    s = table.survivors(path)
                    assert policy_cpu.logits(s, 2)[k] == mid[i, j, b, k]
                    if k not in table.splitters(s):
                        continue
                    for c in (0, 1):
                        leaf = table.survivors((*path, (k, c)))
                        assert policy_cpu.logits(leaf, 1) == tuple(end[i, j, b, k, c])
