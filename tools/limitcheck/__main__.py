"""Check the first-deadline ledgers by counting the leaves of the full prescribed tree."""

import json
from hashlib import sha256
from pathlib import Path

from tools.limitfamily.device import Design

from .dense import exhaustive, plan
from .reference import Reference, check, labels


def representative_paths(ref, s, hist):
    """Produce a path for every joint leaf size, including zero survivors in B."""
    d = ref.d
    n = s**3
    examples = {}

    def add(i, x, tail):
        examples.setdefault(ref.leaf(i, x, tail), (i, x, tail))

    absent = next(c for c in range(len(ref.z) + 1) if c not in ref.z)
    for x in (0, 1):
        for i in (0, 1):
            for p in (0, absent):
                for v in (0, 1):
                    add(i, x, p | (v << (d - 1)))
    for t in range(s):
        x = ((1 << n) - 1) << (t * n)
        if not ref.locate(x)[0]:
            for tail in (0, 1, 3):
                add(0, x, tail)
    for x, prefix in ref.prefix.items():
        if not ref.locate(x)[0]:
            add(0, x, 1)
            add(1, x, 2 * min(prefix))
    check(set(examples) == set(hist), "missing leaf multiplicity")
    return examples


def invalid(device, history):
    for h in (
        history[:-1],
        ((0, 0),) + history[1:],
        ((device.e, 2),) + history[1:],
        ((device.e, 1 - history[0][1]),) + history[1:],
        history[:-1] + (history[0],),
    ):
        try:
            device.terminal("left", h)
        except ValueError:
            continue
        raise AssertionError("accepted malformed or off-policy tape")


def pivots(device, locate, s):
    """Realize each majority mask with the selected bit decisive."""
    n = s**3
    for mask in range(1 << s):
        fixed = sum(((1 << n) - 1) << (n * b) for b in range(s) if mask >> b & 1)
        _, j = locate(fixed)
        b, bit = divmod(j, n)
        rest = [t for t in range(n) if t != bit][: n // 2]
        tie = sum(1 << t for t in rest)
        x = (fixed & ~(((1 << n) - 1) << (n * b))) | ((tie | (((mask >> b) & 1) << bit)) << (n * b))
        for v in (fixed, x, x ^ (1 << j)):
            check(device.location(v) == locate(v), "selected-bit pivot")


def records(device, ref, rows):
    for record in rows:
        row = device.row(record["proposal"])
        check(row is not None and row.kind == record["kind"], "recorded proposal")
        for t, arm in enumerate(("left", "right")):
            i = (row.e_left, row.e_right)[t]
            x = (row.a, row.b)[i]
            edge, j = ref.locate(x)
            v = 1 << (ref.q - 1)
            tail = row.p if edge else 2 * (row.p % v)
            if not edge and j == row.group:
                tail = 1 + 2 * row.auxiliary + (row.p & v)
            path = plan(ref, i, x, tail)
            check(path == device.trace(row, arm), "recorded path")
            digest = sha256(json.dumps(path, separators=(",", ":")).encode()).hexdigest()
            count = ref.leaf(i, x, tail)[t]
            check(count > 0 and count == device.terminal(arm, path), "recorded survivors")
            check(
                record[arm]
                == {"actions_and_readings": digest, "purchases": len(path), "survivors": count},
                "replay entry",
            )


def family(entry):
    s = entry["prime"]
    d = s**4
    groups, locate = labels(s)
    ref = Reference(d, d, groups, locate)
    device = Design(s)
    check(
        (d, d, 2 * d, 2 + d * (d + 4)) == (device.d, device.q, device.k, device.width), "dimensions"
    )
    check((ref.low, groups) == device.address_masses, "address enumeration")
    pivots(device, locate, s)
    check(tuple(ref.image) == device.signals, "binary form evaluations")
    counts = entry["counts"]
    check(device.counts() == counts, "recorded totals")
    hist = ref.verify(counts)
    for pair, tape in representative_paths(ref, s, hist).items():
        path = plan(ref, *tape)
        check(tuple(device.terminal(arm, path) for arm in ("left", "right")) == pair, "leaf count")
        invalid(device, path)
    rows = entry["random"] + entry["targeted"]
    check(len(rows) == 15 and [r["kind"] for r in entry["targeted"]] == ["M", "V", "R"], "samples")
    records(device, ref, rows)
    print(
        f"s={s} width={device.width} size_pairs={len(hist)} signals={len(ref.image)} "
        f"left={counts['left_policy'] / counts['rows']:.9f} "
        f"right={counts['right_policy'] / counts['rows']:.9f}",
        flush=True,
    )


def main():
    root = Path(__file__).resolve().parents[1]
    entries = json.loads((root / "limitfamily/checked.json").read_text())["families"]
    check([row["prime"] for row in entries] == [3, 5, 7], "prime roster")
    size, paths = exhaustive()
    print(f"Small fixture has {size} names and {paths} answer tapes", flush=True)
    for entry in entries:
        family(entry)
    print("All population and prescribed-policy counts matched.")


if __name__ == "__main__":
    main()
