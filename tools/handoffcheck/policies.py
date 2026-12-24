"""Build the control policies and replay decisions from public observations."""

from itertools import product

import numpy as np

from . import BASELINES, FULL, MODELS, SEEDS, require
from .geometry import BITS, ROWS, TESTS

SCORES = tuple(f"{mode}:{seed}" for seed in SEEDS for mode in MODELS.values())
SEED_RULES = tuple("".join(p) for p in product("EL", "EL", "ELX") if "L" in p) + (
    "ELD",
    "EIX",
    "ECX",
    "EOX",
)
NAMES = ("EEE", "EEX", "EED", *(f"{c}:{s}" for s in SEEDS for c in SEED_RULES), *BASELINES)


def schedule(name, budget):
    rule = name.partition(":")[0]
    if rule in BASELINES:
        return "-" * budget
    first, middle, last = rule
    if last == "D":
        return "EDX" if budget == 3 else first + middle + "DX"
    return first + middle * (budget - 2) + last


def choose(valid, points):
    """First maximizer among informative tests. A missing test denotes stopping."""
    return np.where(valid.any(1), np.where(valid, points, -np.inf).argmax(1), -1)


def totals(values, parent):
    return values[parent.next].sum(2, dtype="i4")


def controls(layers, fixed, slot):
    """Solve the finite table backwards, including the secondary cost objective."""
    end = layers[-1]
    end.value = end.greedy = end.banned = end.cert
    end.cost = np.zeros_like(end.value)
    for t in reversed(range(len(layers) - 1)):
        step, child = layers[t : t + 2]
        h = len(layers) - 1 - t
        valid = step.valid
        price = step.w[:, None] + totals(child.cost, step)
        gain = totals(child.value, step)
        best = np.maximum(step.cert, np.where(valid, gain, 0).max(1))
        pick = choose(valid & (gain == best[:, None]) & (gain > 0), -price)
        ix = np.arange(len(best))
        step.value = best
        step.cost = np.where(pick < 0, 0, price[ix, pick])
        legal = valid & (TESTS != slot[step.owner, None])
        step.banned = np.maximum(step.cert, np.where(legal, totals(child.banned, step), 0).max(1))
        e = choose(valid, step.balance)
        follow = totals(child.greedy, step)
        step.greedy = np.where(e < 0, step.cert, follow[ix, e])
        step.actions = {
            "oracle": pick,
            "E": e,
            "classes": choose(valid, step.class_balance),
            "ec2": choose(valid, -totals(child.uncut, step)),
            "rollout": choose(valid, 16 * follow + step.balance),
            "fixed": choose(
                valid & ((fixed[step.owner, None] >> TESTS) & 1).astype(bool), -TESTS.astype(int)
            ),
        }
        if h == 1:
            # More than two classes permit at most one isolated by a single split.
            isolated = np.where(child.k == 1, child.w, 0)[step.next].max(2)
            formula = np.where(step.k <= 2, step.w, np.where(valid, isolated, 0).max(1))
            require(np.array_equal(formula, best), "one-purchase bound")
            step.actions["X"] = choose(valid, 16 * gain + step.balance)
        if h == 2:
            step.actions["D"] = choose(valid, 16 * gain + step.balance)
    return {
        "q": np.column_stack((step.value, gain)),
        "cost": np.column_stack((step.cost, price)),
        "never": step.banned,
    }


def play(menus, layers, logits, archive):
    """A single recursive call implements a shared prefix for all its continuations."""
    b = len(layers) - 1
    m = len(menus.cols)
    require(tuple(archive["names"].tolist()) == NAMES, "unexpected policy roster")
    stages = [schedule(name, b) for name in NAMES]
    require(np.array_equal(archive["stages"], [list(s) for s in stages]), "schedule labels")
    observed = archive["traces"]
    require(
        observed.shape == (len(NAMES), m, 16, b)
        and observed.dtype == np.int8
        and archive["live"].shape == observed.shape[:-1]
        and archive["live"].dtype == np.uint32,
        "bad decision record",
    )
    # Each column of a state matrix is one hidden row. Before any observation
    # every column of a system points at the same decision state.
    system = np.arange(m)[:, None]
    initial = np.broadcast_to(system, (m, 16))
    metrics = np.empty((len(NAMES), m, 5), dtype="i4")

    def branch(t, group, node, live, active, purchases, suffix):
        if t == b:
            won = live == menus.cell
            earned = won.sum(1)
            if suffix is not None:
                require(np.array_equal(earned, suffix), "missed optimal continuation")
            for p in group:
                require(np.array_equal(live, archive["live"][p]), f"terminal names for {NAMES[p]}")
                metrics[p, :, 0] = earned
                metrics[p, :, 1] = (won & (menus.sizes == 1)).sum(1)
                metrics[p, :, 2] = (won & (menus.sizes > 1)).sum(1)
                metrics[p, :, 3] = purchases.sum(1)
                metrics[p, :, 4] = np.bitwise_count(live).sum(1)
            return
        step = layers[t]
        branches = {}
        for p in group:
            name = NAMES[p]
            code = stages[p][t]
            if code in MODELS:
                code = MODELS[code] + ":" + name.partition(":")[2]
            elif code == "-":
                code = name
            branches.setdefault(code, []).append(p)
        for code, team in branches.items():
            if code in step.actions:
                select = step.actions[code][node]
            else:
                points = logits[SCORES.index(code)][step.index[node]]
                valid = step.valid[node]
                select = np.where(valid.any(2), np.where(valid, points, -np.inf).argmax(2), -1)
            a = np.where(active, select, -1)
            for p in team:
                require(np.array_equal(a, observed[p, :, :, t]), f"decision {t + 1} for {NAMES[p]}")
            done = a < 0
            ceiling = suffix
            if code in ("D", "X") and ceiling is None:
                first = (live & (BITS - 1)) == 0
                continuation = np.where(active, step.value[node], menus.sizes)
                ceiling = (first * continuation).sum(1)
            col = menus.cols[system, a]
            answer = (col >> ROWS) & 1
            keep = live & np.where(answer, col, FULL ^ col)
            require(((keep != live) | done).all(), "uninformative purchase")
            if code not in ("fixed", "oracle"):
                require((~done | (live == menus.cell)).all(), "early unresolved stop")
            next_node = step.next[node, a, answer]
            branch(
                t + 1,
                team,
                np.where(done, 0, next_node),
                np.where(done, live, keep),
                ~done,
                purchases + (~done),
                ceiling,
            )

    branch(
        0,
        range(len(NAMES)),
        initial,
        np.full((m, 16), FULL, dtype="u4"),
        np.ones((m, 16), dtype=bool),
        np.zeros((m, 16), dtype="i4"),
        None,
    )
    wins = metrics[:, :, 0]
    after = archive["q"][np.arange(m), observed[:, :, 0, 0] + 1]
    require((wins <= after).all() and (after <= layers[0].value).all(), "opening bound")
    oracle = NAMES.index("oracle")
    require(
        np.array_equal(wins[oracle], layers[0].value)
        and np.array_equal(metrics[oracle, :, 3], layers[0].cost)
        and np.array_equal(wins[NAMES.index("fixed")], archive["fixed"]),
        "control policy",
    )
    for seed in SEEDS:
        exact = wins[NAMES.index(f"ELD:{seed}")]
        require((exact >= wins[NAMES.index(f"ELX:{seed}")]).all(), "two-step domination")
        if b == 3:
            require(np.array_equal(exact, wins[NAMES.index("EED")]), "budget three controls")
    best = layers[0].value
    return {
        "success": wins / 16,
        "identified": metrics[:, :, 1] / 16,
        "ambiguous": metrics[:, :, 2] / 16,
        "unresolved": (16 - wins) / 16,
        "tests": metrics[:, :, 3] / 16,
        "regret": (best - wins) / 16,
        "optimal_root": (after == best).astype(float),
        "first_regret": (best - after) / 16,
        "later_regret": (after - wins) / 16,
        "posterior_rows": metrics[:, :, 4] / 16,
    }
