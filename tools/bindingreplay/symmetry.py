"""Check relabeling and priority semantics independently of the study runner."""

from itertools import combinations, permutations

import numpy as np

from . import require
from .baselines import policies
from .geometry import Cases, batches, exhaustive, static, verify_menu
from .inference import VIEWS, materialize
from .population import Pair, load
from .run import actors, rounded
from .trees import Replay, literal


def subset(group):
    rows = list(verify_menu(group))
    arrays = [np.asarray(field) for field in zip(*rows, strict=True)]
    return Cases(np.array([0]), np.array([group.weight]), *arrays)


def transformed(pair):
    """Reorder tests, complement selected outcomes, then reverse all name labels."""
    m = pair.width
    order = np.arange(m - 1, -1, -1)
    signs = np.arange(m) % 2

    def relabel(w):
        return int(sum(((w >> j & 1) ^ int(signs[i])) << i for i, j in enumerate(order)))

    copy = Pair(m, pair.weight, tuple(tuple(map(relabel, arm[::-1])) for arm in pair.words))
    return copy, order, signs


def check_group(pair, networks):
    """Check tied sets at every history, and actual paths under selected priorities."""
    copy, order, signs = transformed(pair)
    before, after = subset(pair), subset(copy)
    q_orig = before.forced[:, order]
    require(np.array_equal(after.forced, q_orig), "forced count after relabeling")
    m = pair.width
    masks = np.array([sum(((x >> a) & 1) << b for b, a in enumerate(order)) for x in range(1 << m)])
    j, a, b, c = np.indices((m, m, 2, 2))
    at = (slice(None), order[j], order[a], b ^ signs[j], c ^ signs[a])
    for z, w in ((before.count, after.count), (before.h, after.h)):
        require(np.array_equal(z[at], w), "conditional pairs after relabeling")
    j, b = np.indices((m, 2))
    take = (slice(None), order[j], b ^ signs[j])
    lbank, lsuffix = materialize(before)
    rbank, rsuffix = materialize(after)
    checks = 0
    for p in networks.values():
        l2, l3, q2, q3 = lsuffix.predict(p)
        r2, r3, t2, t3 = rsuffix.predict(p)
        require(np.array_equal(rounded(q2[take][..., order]), rounded(t2)), "second logits")
        require(np.array_equal(rounded(q3), rounded(t3)), "final logits")
        require(np.array_equal(masks[l2[take]], r2), "second tied set")
        require(np.array_equal(masks[l3[at]], r3), "final tied set")
        for view in VIEWS:
            x, q = lbank[view].predict(p)
            y, t = rbank[view].predict(p)
            require(np.array_equal(rounded(q[:, order]), rounded(t)), "opening logits")
            require(np.array_equal(masks[x], y), "opening tied set")
            checks += 1
    # The literal test below does not use the producer, the grouped
    # transcript evaluator or a Bellman value to grade a single decision.
    engine = Replay(before)
    orderings = list(permutations(range(m)))
    choices = [t for _, t in policies(engine)]
    for p in list(networks.values())[:6]:
        middle, end, *_ = lsuffix.predict(p)
        choices.extend((lbank[v].predict(p)[0], middle, end) for v in VIEWS)
    literal_cases = 0
    for initial, middle, last in choices:
        expected = engine.replay(initial, middle, last)
        for i, words in enumerate(pair.words):
            for pid in (0, len(orderings) // 3, len(orderings) - 1):
                opening = initial[i] if initial.ndim == 1 else initial[i, pid]
                observed = literal(words, orderings[pid], opening, middle[i], last[i])
                require(np.array_equal(expected[i, pid, :3], observed), "literal policy replay")
                literal_cases += len(words)
    return checks, literal_cases


def symmetries(folder, *, pilot=False):
    models, _ = actors(folder, pilot=pilot)
    done = set()
    tests = names = 0
    for m in (5,) if pilot else (5, 6, 7):
        for group in load(m):
            if group.n in done or (pilot and group.n != 16):
                continue
            probes, literal_count = check_group(group, models)
            tests += probes
            names += literal_count
            done.add(group.n)
    return dict(sizes=sorted(done), transformations=tests, individual_name_replays=names)


def small():
    """All distinct four-test supports through size five, including early stops.

    On an active two-answer cell a third test can solve size 2 fully or a
    larger cell exactly once iff a ticket exists. Test all forced openings.
    """
    passed = singleton_first = singleton_second = 0
    for n in range(2, 6):
        for words in combinations(range(16), n):
            if any(len({w >> j & 1 for w in words}) == 1 for j in range(4)):
                continue
            flags, _, _ = batches(words, 4)
            cells, tickets, thirds, best = static(words, 4, flags)
            forced, cost, opt = zip(*exhaustive(words, 4), strict=True)
            # Use two copies so that the ordinary paired policy machinery
            # is exercised even when checking a single support.
            row = Cases(
                np.array([0]),
                np.array([1]),
                *(
                    np.stack([x, x])
                    for x in (
                        words,
                        cells,
                        tickets,
                        thirds,
                        best,
                        forced,
                        np.negative(cost),
                        np.negative(opt),
                    )
                ),
            )
            engine = Replay(row)
            one = next(t for name, t in policies(engine) if name == "oracle")
            _, second, third = one
            for j in range(4):
                t = engine.replay(np.array([1 << j, 1 << j], np.uint8), second, third)
                require(
                    (t[..., 1] == forced[j]).all() and (t[..., 2] == -cost[j]).all(),
                    "small exact check",
                )
            singleton_first += int((engine.first == 1).any())
            singleton_second += int((cells == 1).any())
            passed += 1
    return dict(menus=passed, singleton_first=singleton_first, singleton_second=singleton_second)
