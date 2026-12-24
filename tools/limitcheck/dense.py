"""Generate names from ordinary sites, independently of the proposal decoder."""

from collections import Counter
from itertools import product

from tools.limitfamily.device import Design

from .reference import Reference, check


class Small(Design):
    """Matched edges in three directions, with a nonuniform marker assignment."""

    def __init__(self):
        self._dimensions(4, 7)
        self.groups = {x: (False, x % 3) for x in range(16)}
        for a, b in ((1, 9), (4, 6), (12, 13)):
            self.groups[a] = self.groups[b] = (True, (a ^ b).bit_length() - 1)

    def location(self, x):
        return self.groups[x]

    @property
    def address_masses(self):
        return 6, {j: sum(g == (False, j) for g in self.groups.values()) for j in range(3)}


def plan(ref, i, x, tail):
    """Test indices and bits for any answer tape, even for an impossible path."""
    d, q = ref.d, ref.q
    test = 2 * d + q + 1
    queries = [test + d * (q + 1), *range(i * d, (i + 1) * d)]
    edge, j = ref.locate(x)
    offset = test + j * (q + 1)
    if edge:
        queries.extend(range(2 * d, 2 * d + q))
    elif tail & 1:
        queries.extend([offset, *range(offset + 3, offset + q + 1), 2 * d + q - 1])
    else:
        queries.extend([offset, *range(2 * d, 2 * d + q - 1)])
    tape = i | (x << 1) | (tail << (d + 1))
    return tuple((a, (tape >> l) & 1) for l, a in enumerate(queries))


def proposals(ref):
    """d = 4, q = 7. The five auxiliary bits themselves form the signal key."""
    rows = {}
    marker_ids = {}
    for x in range(16):
        edge, j = ref.locate(x)
        for p in range(128):
            right = (x.bit_count() + p.bit_count()) % 2
            rows[16 * p + x] = ("P", x, x, p, 0, 1 - right, right, -1, 0, 0)
            if not edge:
                continue
            c = (x >> j) & 1
            y = x ^ (1 << j)
            for line, (b, h, f) in enumerate(((x, 1, 0), (y, 0, 0), (y, 1, c))):
                if right ^ c != f:
                    continue
                for val, label in ((p, "D"), (p ^ 64, "V")):
                    if label == "V" and p % 64 not in ref.z:
                        continue
                    for e in (0, 1):
                        rank = 2048 * (1 + 2 * line + e) + 16 * val + x
                        rows[rank] = (label, x, b, val, h, e, 1 - e, -1, 0, 0)
        if edge:
            continue
        for i, v, y in product(range(2), range(2), range(32)):
            z, c = ref.image[y]
            a, b = (z, x) if i else (x, z)
            p = c + 64 * v
            rank = 7 * 2048 + 16 * (64 * i + 32 * v + y) + x
            rows[rank] = ("R", a, b, p, 0, i, i, j, 7, y)
            # Either orientation can generate a marker. Keep its first proposal.
            for u, e in product(range(2), repeat=2):
                marker = ("M", a, b, p, 0, e, e if u else 1 - e, j, 1 + 2 * u, 0)
                proposal = 8 * 2048 + 512 * (8 * e + 4 * u + 2 * v + i) + 16 * y + x
                marker_ids[marker] = min(marker_ids.get(marker, proposal), proposal)
    rows.update((rank, desc) for desc, rank in marker_ids.items())
    return rows


def exhaustive():
    device = Small()
    groups = Counter(j for edge, j in device.groups.values() if not edge)
    ref = Reference(4, 7, groups, device.location)
    expected = proposals(ref)
    check(device.proposals == 24576, "proposal space")
    # Both (0,15) orientations generate the same marker at prefix zero.
    first = 8 * 2048 + 16 * ref.image.index((15, 0))
    second = 8 * 2048 + 512 + 15
    check(
        ref.cross[0][0] == 2 and first in expected and second not in expected,
        "fixture needs a duplicate with distinct addresses",
    )
    ends = [Counter(), Counter()]
    inspected = set()
    words = [set(), set()]
    for rank in range(24576):
        row = device.row(rank)
        if rank not in expected:
            check(row is None, "proposed hole accepted")
            continue
        kind, a, b, p, h, left, right, group, mark, y = expected[rank]
        check(
            row is not None
            and row.proposal == rank
            and (
                row.kind,
                row.a,
                row.b,
                row.p,
                row.h,
                row.e_left,
                row.e_right,
                row.group,
                row.markers,
                row.auxiliary,
            )
            == expected[rank],
            "wrong row",
        )
        for t, (arm, i) in enumerate((("left", left), ("right", right))):
            x = (a, b)[i]
            edge, j = ref.locate(x)
            tail = p if edge else 2 * (p % 64)
            if not edge and j == group:
                tail = 1 + 2 * y + 64 * (p // 64)
            ends[t][i, x, tail] += 1
            key = (arm, kind, mark, group)
            ordinary = a | (b << 4) | (p << 8) | (h << 15)
            if group >= 0:
                ordinary |= (mark | (y << 3)) << (16 + 8 * group)
            word = ordinary | (i << 48)
            words[t].add(word)
            if key not in inspected:
                inspected.add(key)
                check(
                    all(device.read(row, arm, j) == (word >> j) & 1 for j in range(49)), "bit order"
                )
                check(device.trace(row, arm) == plan(ref, i, x, tail), "trace")
    check(all(len(support) == len(expected) for support in words), "duplicate response word")
    counted = Counter()
    for tape in product(range(2), range(16), range(128)):
        history = plan(ref, *tape)
        truth = tuple(c[tape] for c in ends)
        measured = tuple(device.terminal(arm, history) for arm in ("left", "right"))
        check(truth == measured == ref.leaf(*tape), "complete-path multiplicity")
        counted[truth] += 1
    check(counted == ref.verify(device.counts()), "histogram")
    return len(expected), counted.total()
