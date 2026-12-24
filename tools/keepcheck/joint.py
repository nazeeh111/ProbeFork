"""Every proper subset of a feasible priority list can be free.

Run from the full repository root. Add --verilog for Icarus Verilog.

    python -BS -m tools.keepcheck.joint
    python -BS -m tools.keepcheck.joint --panel circuit > conflict.json
    python -BS -m probefork retain conflict.json --budget 5 --case 0 --case 15

JOINT.md gives the proof. This example was designed retrospectively.
No policy training or inference from a population is involved.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
import json


def check(value, why):
    if not value:
        raise ValueError(why)


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def instance(b, k):
    """A repetition code on the suffix separates the protected rows."""
    check(
        type(b) is int and type(k) is int and 5 <= b <= 12 and 2 <= k <= 2 ** ((b - 1) // 3),
        "explicit expansion uses 5 ≤ b ≤ 12 and 2 ≤ k ≤ 2^floor((b−1)/3)",
    )
    n = 1 << b
    length = (b - 1) // 3

    def code(x):
        return sum(7 << (3 * j + 1) for j in range(length) if x >> j & 1)

    high = 1 | code((1 << length) - 1)
    protected = (*map(code, range(k - 1)), high)
    axes = [sum(1 << x for x in range(n) if x >> j & 1) for j in range(b)]
    ordinary = [(0, x) for x in protected]
    ordinary.extend((j, x) for j in range(1, b) for x in (0, high))
    columns = [axes[j] ^ (1 << (x ^ (1 << j))) for j, x in ordinary]
    special = set()
    for x in protected:
        for y in [x, *(x ^ (1 << j) for j in range(b))]:
            if y & 1:
                special.add(y)
    special.update(high ^ 1 ^ (1 << j) for j in range(1, b))
    columns.append(sum(1 << x for x in special))
    return n, tuple(columns), protected, ordinary


def critical_policy(cols, k, marked, b):
    """A pure function of the public survivor set and remaining budget."""

    def action(live, h):
        if not h or not live & marked:
            return None
        # Simulated alternatives can reach states outside the prescribed
        # tree. Stop on those histories if the next test is constant.
        j = len(cols) - 1 if h == b else k + 2 * (b - h - 1) + int(not live & cols[-1])
        return j if 0 < live & cols[j] < live else None

    return action


def follow(n, cols, b, choose, *, reject_waste=False):
    @cache
    def at(live, h):
        if live.bit_count() == 1:
            return live
        if not h:
            return 0
        probe = choose(live, h)
        if probe is None:
            return 0
        side = live & cols[probe]
        if side in (0, live):
            # Contract redundant suffix readings to obtain an equivalent tree.
            check(not reject_waste, "wasted purchase")
            return at(live, h - 1)
        return at(side, h - 1) | at(live ^ side, h - 1)

    return at((1 << n) - 1, b)


def exact(n, cols, b, marked):
    """Optimize both orders directly, without integer weights or row copies."""

    @cache
    def node(live, h):
        if live.bit_count() == 1:
            ok = int(bool(marked & live))
            return (1, ok), (ok, 1)
        score, keep = (0, 0), (0, 0)
        if h:
            for p in cols:
                z = live & p
                if z and z != live:
                    u, v = node(z, h - 1)
                    w, x = node(live ^ z, h - 1)
                    score = max(score, (u[0] + w[0], u[1] + w[1]))
                    keep = max(keep, (v[0] + x[0], v[1] + x[1]))
        return score, keep

    a, c = node((1 << n) - 1, b)
    count = node.cache_info().currsize
    node.cache_clear()
    return [*a, *c], count


def panel(b, k, device):
    from probefork import Table, Panel
    from probefork.realize import circuit, grating

    n, cols, _, _ = instance(b, k)
    board, probes = (circuit if device == "circuit" else grating)(Table(n, cols))
    return Panel.from_dict(dict(**board, probes=probes, invert=[0] * len(probes)))


def example(b, k):
    n, cols, centers, probes = instance(b, k)
    marked = sum(1 << x for x in centers)
    width = len(cols)
    check(width == k + 2 * b - 1, "width")
    check(len(set(tuple((q >> x) & 1 for q in cols) for x in range(n))) == n, "incomplete words")
    check(
        all((x ^ y).bit_count() >= 3 for x in centers for y in centers if x != y),
        "overlapping stars",
    )
    check(all(q.bit_count() != n // 2 for q in cols), "balanced opening")
    check(cols[-1].bit_count() == k + 2 * b - 2, "marker mass")
    check(len({min(p, (1 << n) - 1 - p) for p in cols}) == width, "duplicate cuts")
    defects = cols[-1]
    for idx, (j, x) in enumerate(probes):
        normal = sum(1 << v for v in range(n) if v >> j & 1)
        check(normal ^ cols[idx] == 1 << (x ^ (1 << j)), "unexpected exception")
        defects |= normal ^ cols[idx]
    count = defects.bit_count()
    check(count == k + 3 * b - 2, "exception mass")
    for x in centers:
        neighbors = sum(1 << (x ^ (1 << j)) for j in range(b))
        for j, q in enumerate(cols):
            other = neighbors & (~q if (q >> x) & 1 else q)
            check(other.bit_count() <= 1, "multi-neighbor test")
            if j < len(probes) and probes[j][1] == x:
                check(not other, "informative at omitted center")

    for i, x in enumerate(centers):

        def leave_one(live, h, opening=i):
            return opening if h == b else k + 2 * (b - h - 1) + int(not live & cols[opening])

        won = follow(n, cols, b, leave_one)
        check(won == ((1 << n) - 1) ^ ((1 << x) | (1 << (x ^ 1))), "incorrect omitted pair")

    base = critical_policy(cols, k, marked, b)
    keep = follow(n, cols, b, base, reject_waste=True)
    check(keep == marked, "wrong incumbent")
    scores, states = exact(n, cols, b, marked)
    check(scores[:3] == [n - 2, k - 1, k], "incorrect unrestricted or constrained maximum")
    check(k <= scores[-1] <= 2 * count, "exception bound")
    return dict(
        budget=b,
        rows=n,
        columns=width,
        centers=list(centers),
        opening_sizes=sorted(Counter(c.bit_count() for c in cols).items()),
        exceptions=count,
        incumbent=list(bits(keep)),
        maximum=scores[0],
        kept_at_maximum=scores[1],
        best_preserving=scores[3],
        price=n - 2 - scores[3],
        proved_minimum_price=n - 2 - 2 * count,
        distinct_states=states,
    )


def integration(b, k, *, verilog):
    from probefork import Retention, PreservingRollout, Table, check_retention
    from tools import optical_replay, verilog_replay

    n, cols, centers, _ = instance(b, k)
    board = Table(n, cols)
    marked = sum(1 << x for x in centers)
    model = PreservingRollout(board, critical_policy(cols, k, marked, b))
    check(model.incumbent(b) == centers, "incumbent mismatch")
    updated = follow(n, cols, b, model.choose, reject_waste=True)
    check(marked & ~updated == 0, "public rollout regressed")
    expected = example(b, k)
    weights = {}
    for direction in ("keep", "total"):
        obj = Retention(board, centers, first=direction)
        proof = obj.proof(b)
        check(check_retention(board, b, centers, proof, first=direction), "public proof rejected")
        want = (expected["best_preserving"], k) if direction == "keep" else (n - 2, k - 1)
        check((proof["solved"], proof["kept"]) == want, "weighted and direct optima differ")
        weights[direction] = len(proof["certificate"]["nodes"])
    check(updated.bit_count() <= expected["best_preserving"], "rollout above optimum")
    physical = []
    for kind in ("circuit", "grating"):
        device = panel(b, k, kind)
        check(device.compile() == board, "compiler mismatch")
        physical.append(kind)
        if kind == "circuit" and not verilog:
            continue
        checker = verilog_replay if kind == "circuit" else optical_replay
        check(
            checker.replay(device.as_dict()) == list(map(list, board.rows())), "independent replay"
        )
        physical.append("Icarus" if kind == "circuit" else "independent optics")
    return dict(
        budget=b,
        centers=list(centers),
        proof_nodes=weights,
        checks=physical,
        preserving_rollout=updated.bit_count(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=("circuit", "grating"))
    p.add_argument("--verilog", action="store_true")
    args = p.parse_args()
    if args.panel:
        data = panel(5, 2, args.panel).as_dict()
    else:
        data = {
            "cases": [example(b, k) for b, k in ((5, 2), (6, 2), (7, 2), (7, 3), (7, 4), (8, 4))],
            "integration": integration(5, 2, verilog=args.verilog),
        }
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
