"""A width-optimal construction among maximum-loss, minimum-support pairs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from probefork import Family, Panel, Table, UnknownOracle
from probefork.realize import circuit, grating
from tools.readergap.prices import require


def partners(q: int, order: int):
    """The first partner supplies the reward name, the others the guard pairs."""
    # In each block send (a,b,c,d) to (1-a,c,d,b) or its complement.
    end = order - order % 4
    for start in range(0, end, 4):
        block = (q >> start) & 15
        first = (1 - (block & 1)) | ((block & 12) >> 1) | ((block & 2) << 2)
        p = q ^ ((block ^ first) << start)
        yield p
        yield p ^ (15 << start)
    for bit in range(end, order):
        yield q ^ (1 << bit)


def records(order, balanced_three=False):
    """Rows of u, v, X, Y, Z. Bit zero comes first in each address."""
    if type(order) is not int or order < 2 or (balanced_three and order != 3):
        raise ValueError("order >= 2, extra balancing available only for order 3")
    size = 1 << order
    for a in range(size):
        for i in (0, 1):
            y = i ^ (a.bit_count() & 1)
            yield a, a, i, y, 1 - y
    rewards = []
    for q in range(size):
        if q.bit_count() % 2 == 0:
            continue
        reward, *others = partners(q, order)
        x = 1 if balanced_three else (q ^ (q >> 1)) & 1
        rewards.append((q, reward, x, 1 - x, 1 - x))
        for j, p in enumerate(others):
            bits = (0, 1)
            if balanced_three:
                bits = (0, 1, 1) if j == 0 else (0, 0)
            for i in bits:
                yield q, p, i, 1 - i, 1 - i
    yield from rewards


def joint(order: int, *, balanced_three=False) -> Table:
    """Ordinary columns followed by X, Y, Z and a control, as bit masks."""
    data = list(records(order, balanced_three))
    n = len(data)
    columns = tuple(
        sum(((row[field] >> bit) & 1) << i for i, row in enumerate(data))
        for field in range(5)
        for bit in range(order if field < 2 else 1)
    )
    # At order two preserve entire pairs despite uneven calibration totals.
    if balanced_three:
        control = ((1 << 16) - 1) | (15 << (n - 4))
    else:
        control = (1 << (8 if order == 2 else n // 2)) - 1
    return Table(n, (*columns, control))


def batches(table, order):
    """Check full laws and all batches through order k that include e."""
    names = range(table.n)
    raw = table.rows()
    sites = [sum(bit << j for j, bit in enumerate(row[:-4])) for row in raw]
    x, y, z, _ = table.columns[-4:]

    def histogram(column):
        return Counter((sites[i], (column >> i) & 1) for i in names)

    require(histogram(y) == histogram(z), "reading law")
    counts = 0
    changed = set()
    for answer in (0, 1):

        def support(other, answer=answer):
            return Counter(
                sites[i] for i in names if (x >> i) & 1 == answer or (other >> i) & 1 == answer
            )

        a, b = support(y), support(z)
        difference = [(v, a[v] - b[v]) for v in set(sites) if a[v] != b[v]]
        changed.update(v for v, _ in difference)
        for length in range(order):
            for bits in combinations(range(2 * order), length):
                mask = sum(1 << j for j in bits)
                subtotal = Counter()
                for v, weight in difference:
                    subtotal[v & mask] += weight
                require(not any(subtotal.values()), "name projection", answer, mask)
                counts += 1 << length
    sizes = Counter(sites)
    require(len(changed) == 1 << order and all(sizes[v] == 2 for v in changed), "support")
    return counts


def solve(table, order, settings):
    """All public optima and common trees. Weight the alternative by m-1."""
    *ordinary, x, y, z, _ = table.columns
    tests = [(c, c, c) for c in ordinary] + [(x, y, z)]
    full = table.full
    root = (full, full, full)

    def buy(state, test, left):
        yes = tuple(s & t for s, t in zip(state, test, strict=True))
        if yes == state or not any(yes):
            return None
        no = tuple(s ^ t for s, t in zip(state, yes, strict=True))
        a, b = best(yes, left - 1), best(no, left - 1)
        return tuple(i + j for i, j in zip(a, b, strict=True))

    @cache
    def best(state, left):
        first, second, third = state
        mass = first.bit_count() + (settings - 1) * second.bit_count()
        require(second.bit_count() == third.bit_count(), "unequal word masses")
        a = mass if (first | second).bit_count() == 1 else 0
        b = mass if (first | third).bit_count() == 1 else 0
        # Stop, or maximize each of five linear objectives separately.
        value = (a, b, a + b, a - b, b - a)
        if left:
            for test in tests:
                candidate = buy(state, test, left)
                if candidate is not None:
                    value = tuple(map(max, value, candidate))
        return value

    h = order + 1
    scores = [buy(root, test, h) for test in tests]
    a, b, shared, gap_a, gap_b = best(root, h)
    require(best(root, h - 1)[3:] == (0, 0), "early contrast")
    best.cache_clear()
    forced = [[row[side] for row in scores] for side in (0, 1)]
    unit = settings << (order - 1)
    hi, lo = [3 * unit] * order, [unit] * order
    require(forced == [hi + lo + [2 * unit], lo + hi + [2 * unit]], "opening values")
    require(
        (a, b, shared, gap_a, gap_b) == (3 * unit, 3 * unit, 4 * unit, 2 * unit, 2 * unit),
        "extremal values",
    )
    require(max(row[0] + row[1] for row in scores) == shared, "opening price")

    if order <= 3:
        for alt, wanted in zip((y, z), forced, strict=True):
            tables = tuple(Table(table.n, (*ordinary, c)) for c in (x,) + (alt,) * (settings - 1))
            values = UnknownOracle(tables, target="specimen").q(h)
            require([v.solved for v in values] == wanted, "public oracle")

    return {
        "settings": settings,
        "openings": forced,
        "common": shared,
        "max_contrasts": [gap_a, gap_b],
        "loss": a + b - shared,
    }


def decisions(order, balanced_three=False):
    table = joint(order, balanced_three=balanced_three)
    size = 1 << order
    degree = 2 * (order // 4) + order % 4
    expected = 40 if balanced_three else (2 * degree + 3) * (size // 2)
    require(table.n == expected and table.m == 2 * order + 4, "dimensions")
    pairs = {(u, v) for u, v, *_ in records(order, balanced_three) if u != v}
    require(len(pairs) == degree * (size // 2), "partner count")
    for mask in range(1, size - 1):
        require(len({(q & ~mask) | (p & mask) for q, p in pairs}) == size, "missing mixed address")
    return {
        "order": order,
        "balanced_three": balanced_three,
        "names": table.n,
        "width": table.m - 3,
        "matched_outcomes": batches(table, order),
        "joint_sha256": sha256(json.dumps(table.columns).encode()).hexdigest(),
        "results": [solve(table, order, m) for m in ((2, 3, 5) if order <= 3 else (2,))],
    }


def device(order, balanced_three, kind):
    """Rebuild one apparatus. Independently replay every installed response."""
    from tools import optical_replay, verilog_replay

    table = joint(order, balanced_three=balanced_three)
    *ordinary, x, y, z, control = table.columns
    full = Table(table.n, (*ordinary, control, x, y, z))
    # A spare grating stripe separates the intentionally duplicated masks.
    tag = sum(1 << i for i in range(1, table.n, 2))
    make = circuit if kind == "circuit" else grating
    spec, probes = make(Table(table.n, (tag, *full.columns)))
    require(len(set(map(str, spec["hypotheses"]))) == table.n, "physical duplicates")
    probes = probes[1:]
    if kind == "grating":
        require(len({(p["u"], p["v"]) for p in probes[-3:]}) == 1, "detector moved")

    def panel(selected):
        return Panel.from_dict({**spec, "probes": selected, "invert": [0] * len(selected)})

    installed = panel(probes)
    require(installed.compile() == full, "instrument compilation")
    basic = panel(probes[:-4])
    old, base, a, b = [panel(probes[:-4] + [p]) for p in probes[-4:]]
    matched = order >= 4 or balanced_three
    for alt in (a, b):
        try:
            Family(basic, base, alt, old, len(ordinary)).check()
        except ValueError as error:
            require(not matched and str(error) == "joint probe histograms changed", error)
        else:
            require(matched, "expected the stronger matching test to fail")
    runner = verilog_replay if kind == "circuit" else optical_replay
    actual = runner.replay(installed.as_dict())
    require(actual == [list(row) for row in full.rows()], "independent replay")
    return {
        "order": order,
        "balanced_three": balanced_three,
        "device": kind,
        "names": table.n,
        "responses": table.n * full.m,
        "family_check": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", action="store_true", help="run Icarus and field checks")
    parser.add_argument("--print", action="store_true", help="print the fresh receipt section")
    args = parser.parse_args()
    cases = [(2, False), (3, False), (3, True), (4, False)]
    if args.devices:
        label = "devices"
        result = [device(k, extra, kind) for k, extra in cases for kind in ("circuit", "grating")]
    else:
        label = "decisions"
        result = [decisions(k, extra) for k, extra in [*cases, (5, False)]]
    if args.print:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        receipt = json.loads(Path(__file__).with_name("compact.json").read_text())
        require(result == receipt[label], "stale compact receipt", label)
        print("Verified", len(result), label)


if __name__ == "__main__":
    main()
