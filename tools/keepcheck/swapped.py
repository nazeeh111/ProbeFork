"""Preserving named cases under one changed measurement and identical full laws.

The symmetric example uses two exchanges and matches every price on fewer
than K requested names. The sparse example uses just one exchange. In both
families the price of preserving the complete incumbent can change by an
asymptotically full population. See JOINT.md for the proofs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json

from .joint import bits, check, exact, follow


@dataclass(frozen=True)
class Pair:
    """Common ordinary columns, two final probes, selected cases, bank split."""

    n: int
    columns: tuple[int, ...]
    probes: tuple[int, int]
    protected: tuple[int, ...]
    b: int
    k: int
    sparse_arm: bool = False

    def side(self, j):
        return (*self.columns, self.probes[j])

    def incumbent(self, j):
        # Query the distinguishing bit, then the special test. If priorities
        # remain, finish the address on the observed special side.
        cols = self.side(j)
        marked = sum(1 << x for x in self.protected)

        def choose(live, h):
            if not h or not live & marked:
                return None
            if h == self.b + 1:
                t = len(cols) - 1
            elif h == self.b:
                t = len(cols) - 2
            else:
                # In the sparse small bank both protected branches need
                # the low-omitting version to distinguish the extra star.
                small = self.sparse_arm and (live & cols[-1])
                t = self.k + 2 * (self.b - h - 1) + int(not small and not live & cols[-2])
            return t if 0 < live & cols[t] < live else None

        return choose


def centers(b, k):
    """Encode the 2K address suffixes by the binary single-error check."""
    check(
        type(b) is type(k) is int and 6 <= b <= 12 and k >= 2,
        "use 6 to 12 bits for finite examples",
    )
    payload = tuple(j for j in range(1, b) if j & (j - 1))
    check(2 * k <= 1 << len(payload), "too many pairs for the suffix code")

    def suffix(i):
        # Positions 1..b-1 are the suffix. Their binary labels are the
        # columns of the check matrix. Use the power-of-two positions
        # for parity. No one or two suffix positions have zero XOR.
        z = 0
        parity = 0
        for bit in bits(i):
            j = payload[bit]
            parity ^= j
            z |= 1 << j
        for bit in bits(parity):
            z |= 1 << (1 << bit)
        return z

    return tuple(tuple(suffix(2 * i + r) + int(i == k - 1) for r in (0, 1)) for i in range(k))


def ordinary(b, groups):
    """Each probe omits all centers of one pair (one in the sparse example)."""
    n = 1 << b
    coordinates = tuple(sum(1 << v for v in range(n) if v >> j & 1) for j in range(b))
    tests = tuple(
        [(0, i) for i in range(len(groups))]
        + [(j, i) for j in range(1, b) for i in (0, len(groups) - 1)]
    )
    cols = [coordinates[j] ^ sum(1 << (x ^ (1 << j)) for x in groups[i]) for j, i in tests]
    marked = set()
    C = [x for group in groups for x in group]
    for x in C:
        check(all(x == y or (x >> 1 ^ y >> 1).bit_count() >= 3 for y in C), "suffix distance")
        if x & 1:
            marked.add(x)
            for j in range(1, b):
                marked.update((x ^ (1 << j), x ^ (1 << j) ^ 1))
        else:
            marked.add(x ^ 1)
    cols.append(sum(1 << x for x in marked))
    check(len(marked) < n // 2 - 2, "special probe too populous")
    for i, group in enumerate(groups):

        def run(s, h, first=i):
            return first if h == b else len(groups) + 2 * (b - h - 1) + int(not s & cols[first])

        lost = ((1 << n) - 1) ^ follow(n, cols, b, run)
        check(lost == sum((1 << x) | (1 << (x ^ 1)) for x in group), "ordinary schedule")
    for x in C:
        neighbors = sum(1 << (x ^ (1 << j)) for j in range(b))
        for idx, p in enumerate(cols):
            excluded = neighbors & (~p if p >> x & 1 else p)
            check(excluded.bit_count() <= 1, "test excludes multiple neighbors")
            if idx < len(tests) and x in groups[tests[idx][1]]:
                check(excluded == 0, "informative omission")
    changed = cols[-1]
    for p, (j, _) in zip(cols[:-1], tests, strict=True):
        changed |= p ^ coordinates[j]
    return tuple(cols), changed.bit_count()


def symmetric(b, k):
    groups = centers(b, k)
    cols, count = ordinary(b, groups)
    check(count == 2 * k + 6 * b - 4, "exception count")
    n = 1 << b
    clone = tuple(c | (c << n) for c in cols)
    bank = ((1 << n) - 1) << n
    flip = (1 << groups[0][0]) | (1 << groups[-1][1])
    end = bank ^ (flip | (flip << n))
    priority = tuple(sorted([v[0] for v in groups] + [n + v[1] for v in groups]))
    return Pair(2 * n, clone, (bank, end), priority, b, k)


def check_pair(pair, full=False):
    a, b = pair.probes
    n = pair.n
    marked = sum(1 << i for i in pair.protected)
    for j in (0, 1):
        wins = follow(n, pair.side(j), pair.b + 1, pair.incumbent(j), reject_waste=True)
        check(wins == marked, "different incumbent success set")
    ordinary = [sum((c >> r & 1) << i for i, c in enumerate(pair.columns)) for r in range(n)]
    shift = len(pair.columns)
    x, y = ([w + ((p >> r & 1) << shift) for r, w in enumerate(ordinary)] for p in (a, b))
    check(sorted(x) == sorted(y) and len(set(x)) == n, "full law mismatch")
    # Only a changed row can change its isolation flag when the entire
    # labeled law is fixed. All fixed projections are cheap at small b.
    changed = tuple(bits(a ^ b))
    if full:
        for testset in range(1 << shift):
            # Without the last probe the submatrices coincide.
            selected = testset | (1 << shift)
            lx, ly = (Counter(t & selected for t in rows) for rows in (x, y))
            check(lx == ly, "different labeled law on a projection")
            for i in changed:
                check(
                    (lx[x[i] & selected] == 1) == (ly[y[i] & selected] == 1), "different fixed flag"
                )
    return dict(
        rows=n,
        budget=pair.b + 1,
        tests=shift + 1,
        changed=list(changed),
        required=pair.protected,
        matched_projections=(2 << shift) if full else None,
    )


def demonstrate(b, k):
    pair = symmetric(b, k)
    info = check_pair(pair, full=b == 6)
    n = 1 << b
    mask = sum(1 << x for x in pair.protected)
    outcomes = []
    for j in (0, 1):
        if b == 6:
            result, _ = exact(2 * n, pair.side(j), b + 1, mask)
        else:
            # The banks have equal menus. Solve two one-bank problems.
            p = pair.probes[j]
            cols = [c & ((1 << n) - 1) for c in pair.columns]
            results = []
            for m in (mask & ~p, mask & p):
                goal = (m >> n) | (m & ((1 << n) - 1))
                u, _ = exact(n, cols, b, goal)
                results.append(u)
            result = list(map(sum, zip(*results, strict=True)))
        check(result[0] == 2 * n - 8 and result[2] == 2 * k, "global optimum")
        outcomes.append(result)
    check(outcomes[0][1] == 2 * k - 2 and outcomes[1][1] == 2 * k, "priority losses")
    check(
        outcomes[1][3] == 2 * n - 8 and outcomes[0][3] <= 4 * (2 * k + 6 * b - 4), "protected bound"
    )
    return dict(
        **info,
        free_through=k - 1,
        maximum=2 * n - 8,
        kept_at_maximum=[r[1] for r in outcomes],
        best_preserving=[r[3] for r in outcomes],
        difference=outcomes[1][3] - outcomes[0][3],
    )


def sparse(b):
    """Exchange a single old pair. The smaller bank supplies a second obstruction."""
    check(type(b) is int and 6 <= b <= 10, "finite sparse example size")
    n = 1 << b
    low, high, z = 0, 15, 48
    groups = ((low,), (high,))
    cols, count = ordinary(b, groups)
    check(count == 3 * b, "exception count")

    def old(x):
        return tuple(q >> x & 1 for q in cols)

    def special(j=None, duplicate=False):
        # Probe zero omitted at low returns zero, omitted at high returns one.
        word = [0, 1]
        for i in range(1, b):
            t = z >> i & 1
            word.extend((t ^ int(i == j), t ^ int(duplicate and i == j)))
        return tuple([*word, 0])

    large = [old(i) for i in range(n)] + [special()]
    small = [old(low), old(high)]
    small.extend(old(high ^ (1 << i)) for i in range(b))
    small.extend(old(high ^ 1 ^ (1 << i)) for i in range(1, b))
    small.append(special())
    small.extend(special(i, d) for i in range(1, b) for d in (False, True))
    check(len(set(large)) == n + 1 and len(set(small)) == 4 * b, "duplicate in a bank")
    rows = large + small
    menu = tuple(sum(v << i for i, v in enumerate(column)) for column in zip(*rows, strict=True))
    final = ((1 << len(small)) - 1) << len(large)
    flip = (1 << high) | (1 << (len(large) + 1))
    pair = Pair(
        len(rows),
        menu,
        (final, final ^ flip),
        (low, high, len(large) + small.index(special())),
        b,
        2,
        True,
    )
    # A test on a low-omitting suffix bit must be wrong to block
    # the high case. If all those bits and one marker are supplied, this
    # center is alone in either bank. Its neighbors show necessity.
    relevant = list(range(2, 2 * b, 2))
    for bank in (large, small):
        a = old(high)
        for j in relevant:
            check(
                any({q for q, v in enumerate(w) if v != a[q]} == {j} for w in bank),
                "missing singleton difference",
            )
        check(
            any({q for q, v in enumerate(w) if v != a[q]} == {0, 2 * b} for w in bank),
            "missing zero-bit neighbor",
        )
        check(
            all(
                w == a or any(w[j] != a[j] for j in relevant) or (w[0] != a[0] and w[-1] != a[-1])
                for w in bank
            ),
            "changed identifying sets",
        )
    return pair


def sparse_example(b):
    pair = sparse(b)
    info = check_pair(pair, full=b == 6)
    n = 1 << b
    required = sum(1 << v for v in pair.protected)
    results = [exact(pair.n, pair.side(j), b + 1, required)[0] for j in (0, 1)]
    a, q = results
    check(a[0] == q[0] and a[2] == q[2] == 3, "sparse agreement")
    check(a[3] <= 10 * b + 1 and q[3] >= n - 1, "sparse certificate")
    return dict(
        **info,
        maximum=a[0],
        kept_at_maximum=[a[1], q[1]],
        best_preserving=[a[3], q[3]],
        difference=q[3] - a[3],
    )


def apparatus(pair, device):
    from probefork import Panel, Table
    from probefork.realize import circuit, grating

    # Three final readings of the grating are three reference fields on a
    # single pixel. Keep the first two, drop the auxiliary third reading.
    table = Table(pair.n, (*pair.columns, *pair.probes, 0))
    board, probes = (circuit if device == "circuit" else grating)(table)
    return tuple(
        Panel.from_dict(dict(**board, probes=[*probes[:-3], p], invert=[0] * (table.m - 2)))
        for p in probes[-3:-1]
    )


def integration(pair, verilog):
    from probefork import Table
    from tools import optical_replay, verilog_replay

    verified = []
    for device in ("circuit", "grating"):
        arms = apparatus(pair, device)
        expect = []
        for side, arm in enumerate(arms):
            board = Table(pair.n, pair.side(side))
            check(arm.compile() == board, "incorrect execution")
            expect.append(list(map(list, board.rows())))
        a, b = [arm.as_dict() for arm in arms]
        check(
            a["hypotheses"] == b["hypotheses"]
            and a["apparatus"] == b["apparatus"]
            and a["probes"][:-1] == b["probes"][:-1]
            and a["probes"][-1] != b["probes"][-1],
            "changed hardware",
        )
        verified.append(device)
        if device == "circuit" and not verilog:
            continue
        checker = optical_replay if device == "grating" else verilog_replay
        check([checker.replay(arm) for arm in (a, b)] == expect, "independent predictions")
        verified.append("Icarus" if device == "circuit" else "independent optics")
    return verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=("grating", "circuit"))
    p.add_argument("--arm", choices=("a", "b"), default="a")
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--verilog", action="store_true")
    args = p.parse_args()
    if args.panel:
        pair = sparse(6) if args.sparse else symmetric(6, 2)
        data = apparatus(pair, args.panel)[int(args.arm == "b")].as_dict()
    else:
        data = {
            "symmetric": [demonstrate(b, k) for b, k in ((6, 2), (7, 2), (7, 4), (8, 2))],
            "sparse": [sparse_example(b) for b in (6, 7)],
            "paired_execution": integration(symmetric(6, 2), args.verilog),
            "sparse_execution": integration(sparse(6), args.verilog),
        }
    print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
