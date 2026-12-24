"""Replay row-level evidence. The default run needs only Python 3.11+."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import decision, geometry, lift, minimum, verify
from .verify import CASES, Independent, check, groups, ids, inspect, pack

HERE = Path(__file__).resolve().parent


def record(name):
    return json.loads((HERE / "evidence" / f"{name}.json").read_text(encoding="utf-8"))


def same(observed, expected, name):
    # Distinguish JSON integers, floats and booleans.
    check(
        json.dumps(observed, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        f"evidence mismatch {name}",
    )


def published(seeds, path):
    """Check all numerical fields of the device report without its producer."""
    items = json.loads(path.read_text(encoding="utf-8"))
    pending = {(name, 2) for name in CASES if name.startswith("same-rows")}
    pending.update({("same-rows", 3), ("same-rows", 4)})
    for item in items:
        name, k = item["name"], item["order"]
        check((name, k) in pending, "unexpected or duplicate case")
        pending.remove((name, k))
        size, budget, initial = CASES[name]
        d = k - 2
        n = size << d
        cols = lift.lift(size, initial, d, 3)
        summary = inspect(n, cols, k, budget + d)
        ordinary = pack(n, cols[:-3])
        blocks = groups(ordinary, (1 << (len(cols) - 3)) - 1)
        doubles = [0, 0]
        for block in blocks.values():
            if block.bit_count() == 2:
                doubles[bool(block & (cols[-2] ^ cols[-3]))] += 1
        sides = []
        for i, key in enumerate(("left", "right")):
            base = seeds[name][key]
            rows = base["rows"] * (1 << d)
            tests = Independent(n, (*cols[:-3], cols[i - 3]))
            side = {
                "optimum": tests.best(tests.full, budget + d),
                "fixed": summary["fixed"],
                "forced": tests.forced(budget + d),
                "status": [r["status"] for r in rows],
                "price": [r["solve_loss"] for r in rows],
                "miss_price": [r["miss_loss"] for r in rows],
                "depth": [
                    None if r["minimum_tests"] is None else r["minimum_tests"] + d for r in rows
                ],
            }
            if not d:
                side["attainable_count"] = base["attainable"]
                side["optima"] = [list(ids(v)) for v in base["optimal_masks"]]
            sides.append(side)
        check(type(item["verilog"]) is bool, "simulation metadata")
        expected = {
            "name": name,
            "order": k,
            "n": n,
            "width": summary["width"],
            "budget": budget + d,
            "verilog": item["verilog"],
            "arms": sides,
            "subsets": summary["batches"],
            "changed_next_laws": summary["changed_next"],
            "doubletons": doubles,
            "mixed": summary["mixed"],
        }
        same(item, expected, f"published case {name}, order {k}")
    check(not pending, "missing published cases")
    return len(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--published", action="store_true", help="compare results/audit/rows.json")
    p.add_argument("--exhaustive", action="store_true", help="also replay the population searches")
    p.add_argument(
        "--verilog", action="store_true", help="run device and coverage integration checks"
    )
    p.add_argument("--paths", action="store_true", help="replay the archived numerical study")
    p.add_argument(
        "--against", type=Path, help="also compare coverage data and CSVs from this folder"
    )
    args = p.parse_args()
    seeds = verify.all_cases()
    same(seeds, record("seeds"), "seeds")
    same(lift.audit(), record("lift"), "lift")
    same(geometry.audit(), record("geometry"), "geometry")
    choice = record("decision")
    same(decision.prescribed(), choice["prescribed"], "prescribed purchase")
    same(decision.witness(), choice["witness"], "opening witness")
    result = {"pairs": len(seeds), "geometry": True, "lift": True, "opening": True}
    if args.published:
        result["published"] = published(seeds, HERE.parents[1] / "results/audit/rows.json")
    if args.exhaustive:
        smaller = minimum.audit(progress=True)
        larger = decision.census(progress=True)
        same(smaller, record("minimum"), "gap minimum")
        same(larger, choice["census"], "opening minimum")
        for n, counts in smaller["by_population"].items():
            other = larger["by_population"].get(n, {})
            for key in ("profiles", "gaps"):
                check(counts.get(key, 0) == other.get(key, 0), f"census disagreement {n}, {key}")
        result["population_searches"] = True
    if args.verilog:
        from . import constraints

        same(constraints.audit(verilog=True), record("constraints"), "device integration")
        result["device_integration"] = True
    if args.paths or args.against:
        from . import paths

        with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            replay = paths.audit(paths.compile_solver(tmp), against=args.against)
        same(replay, record("paths"), "policy paths")
        result["episodes"] = replay["episodes"]
        result["compared_coverage"] = bool(args.against)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
