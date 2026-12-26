"""Verify the screen construction, execute both policies and price small cases."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

from . import family, masks, rows
from tools.unknowncheck.reader import frontier


HERE = Path(__file__).resolve().parent


def check(ok, *what):
    if not ok:
        raise AssertionError(what)


def run_paths(catalog, h, aligned, informed):
    """Each call to read appends an actual test and its answer. Check nonanticipation."""
    n = 1 << h
    changed = 3*h-3
    mark, flag = changed-1, changed-2
    next_test, groups = {}, defaultdict(list)
    for side in (0, 1):
        for name, record in enumerate(catalog):
            history = []

            def read(test):
                key = tuple(history)
                check(next_test.setdefault(key, test) == test, "private action")
                check(test not in dict(history) and 0 <= test <= changed, "bad purchase")
                answer = record[test if test != changed else test+side]
                history.append((test, answer))
                return answer

            if informed:
                shift = read(changed)*(h-1)
                for j in range(h-1):
                    read(shift+j)
            else:
                for d in range(h-1, 2, -1):
                    if read(2*(h-1)+d-3):
                        for j in range(d-1):
                            read(h-1+j)
                        read(mark)
                        break
                else:
                    if read(flag):
                        read(1)
                        read(mark if n-aligned == 4 else h-1)
                    else:
                        read(1 if read(changed) else 0)
            check(len(history) == h, "cost", history)
            groups[tuple(history)].append((side, name))
    check(len(groups) == n, "leaf count")
    public = assisted = 0
    for group in groups.values():
        public += len(group) if len({name for _, name in group}) == 1 else 0
        assisted += sum(sum(x == side for x, _ in group) == 1 for side in (0, 1))
    return public, assisted, 2*n*h


def structure(h, aligned):
    n = 1 << h
    records = tuple(rows(h, aligned))
    regular = [r[:-3] for r in records]
    check(regular[0] == regular[1] and len(set(regular)) == n-1, "ordinary names")
    *cols, a, b, control = masks(h, aligned)
    check(len(cols) == 3*h-3, "width")
    check((a ^ b).bit_count() == n-aligned and any((a ^ b) >> i & 1
                                                    for i in range(2, n)), "change")
    check(all((a & c).bit_count() == (b & c).bit_count() for c in cols), "joint law")
    check(control & 3 == 0 and a & 3 == b & 3 == 2, "pair")
    full = (1 << n)-1
    for extra in (a, b, control):
        cuts = {min(c, full ^ c) for c in (*cols, extra)}
        check(extra.bit_count() == n//2 and 0 not in cuts and len(cuts) == len(cols)+1,
              "degenerate test", h, aligned, extra)
    # At a perfect split each setting must have exactly half its names in each child.
    flag = cols[-2]
    for i in range(3, h+1):
        prefix = (1 << (1 << i))-1
        bottom = flag if i == 3 else cols[2*(h-1)+i-4]
        check([t for t in cols if (prefix & t).bit_count() == 1 << (i-1)] == [bottom],
              "ordinary balance", h, aligned, i)
        if i < h:
            slices = [prefix & ~e for e in (a, b)]
            check(all(s.bit_count() == 1 << (i-1) for s in slices), "e on prefix")
            balanced = [t for t in cols if all((s & t).bit_count() == 1 << (i-2)
                                                for s in slices)]
            check(balanced == ([] if i == 3 else [bottom]), "after e", h, aligned, i)
    last = 255 & ~flag
    check(last == 23 and all((t & last).bit_count() != 2 for t in (*cols, a)),
          "core fails to obstruct")
    pair = tuple(run_paths(records, h, aligned, flag) for flag in (False, True))
    check(pair == ((2*n-3, 2*n-2, 2*n*h), (2*aligned, 2*n, 2*n*h)), "strategy", pair)
    if h <= 5:
        sets = tuple(tuple(sum(v << j for j, v in enumerate((*r[:-3], r[k])))
                           for r in records) for k in (-3, -2))
        check(frontier(sets, len(cols)+1, h) == pair, "unrestricted solver", h, aligned)
    return [h, aligned, len(cols)+1, str(Fraction(2, 2*(n-aligned)-1)), *pair]


def physical(h, aligned, device):
    f = family(h, aligned, device)
    records = tuple(rows(h, aligned))
    intended = {"base": [list(r[:-3]) for r in records]}
    for k, arm in zip((-3, -2, -1), ("left", "right", "control"), strict=True):
        intended[arm] = [[*r[:-3], r[k]] for r in records]
    if device == "circuit":
        from tools.verilog_replay import replay_family
        actual = replay_family(f.as_dict())
    else:
        from tools.optical_replay import replay
        actual = {k: replay(getattr(f, k).as_dict()) for k in intended}
    check(intended == actual, device, h, aligned)
    return sum(len(row) for table in intended.values() for row in table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", action="store_true", help="also run Icarus and field checks")
    parser.add_argument("--save", type=Path, help="write fresh results to a new directory")
    args = parser.parse_args()

    def compare(name, data):
        contents = json.dumps(data, separators=(", ", ": "))+"\n"
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            with (args.save/name).open("x") as fp:
                fp.write(contents)
        else:
            check(contents == (HERE/name).read_text(), "receipt", name)

    if args.physical:
        tests = []
        for h, aligned in ((4, 4), (4, 6), (4, 12), (5, 14)):
            for device in ("circuit", "grating"):
                tests.append((h, aligned, device, physical(h, aligned, device)))
                print(*tests[-1], flush=True)
        compare("physical.json", tests)
    else:
        results = []
        for h in range(4, 10):
            result = [structure(h, d) for d in range(4, (1 << h)-3, 2)]
            results.extend(result)
            print(f"{len(result)} cases with {h} purchases", flush=True)
        compare("bounds.json", results)


if __name__ == "__main__":
    main()
