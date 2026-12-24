"""Independent simulator and finite-budget planner. Run from the project root.

    python3 -I -S tools/replicate.py --examples
    python3 -I -S tools/replicate.py catalog.jsonl.gz

One result per record on stdout, one audit summary per input on stderr.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import operator
import sys
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def natural(x, limit=None):
    require(type(x) is int and x >= 0 and (limit is None or x < limit),
            f"expected unsigned integer below {limit}, got {x!r}")
    return x


def circuit(apparatus, candidates, measurements):
    """Evaluate a fault on every stimulus at once, with a bit per stimulus."""
    n = natural(apparatus["inputs"])
    gates = apparatus["gates"]
    width = n + len(gates)
    natural(apparatus["out"], width)
    operations = {"or": operator.or_, "and": operator.and_, "xor": operator.xor}
    netlist = [(operations[k], natural(a, i), natural(b, i))
               for i, (k, a, b) in enumerate(gates, n)]
    inputs = [0] * n
    readouts = []
    for j, p in enumerate(measurements):
        vector = natural(p["vector"], 1 << n)
        for wire in range(n):
            inputs[wire] |= ((vector >> wire) & 1) << j
        readouts.append(natural(p["wire"], width))
    high = (1 << len(measurements)) - 1
    for fault in candidates:
        site = natural(fault["site"], width)
        values = inputs.copy()
        if "stuck" in fault:
            stuck = high * natural(fault["stuck"], 2)
            if site < n:
                values[site] = stuck
        else:
            require(site >= n, "rewiring requires a gate")
            pin = natural(fault["pin"], 2)
            source = natural(fault["source"], site)
        for pos, (operation, a, b) in enumerate(netlist, n):
            if pos == site:
                if "stuck" in fault:
                    values.append(stuck)
                    continue
                a, b = (source, b) if pin == 0 else (a, source)
            values.append(operation(values[a], values[b]))
        yield [(values[w] >> j) & 1 for j, w in enumerate(readouts)]


def optics(apparatus, candidates, measurements):
    """Collect aperture weights per phase, then cancel opposite phases."""
    if apparatus.get("geometry")=="grating":
        from cmath import rect,pi
        # A separate direct sum of phasors over explicit hole coordinates.
        for mask in candidates:
            row=[]
            for p in measurements:
                z=complex(*p["ref"])
                for x,y,w in mask["sites"]:
                    z+=rect(w,-2*pi*(x*p["u"]+y*p["v"])/apparatus["period"])
                row.append(int(abs(z)**2>p["cut"]+.5))
            yield row
        return
    require(apparatus["period"] == 4, "expected four samples per pitch")
    for mask in candidates:
        response = []
        fields = {}
        for sensor in measurements:
            u, v = sensor["u"], sensor["v"]
            if (u, v) not in fields:
                weights = [0] * 4
                for x, y, w in mask["sites"]:
                    weights[(u * x + v * y) % 4] += w
                fields[u, v] = weights[0] - weights[2], weights[3] - weights[1]
            real, imag = fields[u, v]
            a, b = sensor["ref"]
            power = (real + a) ** 2 + (imag + b) ** 2
            response.append(int(2 * power > 2 * sensor["cut"] + 1))
        yield response


def simulate(panel):
    probes = panel["probes"]
    polarity = [natural(i, 2) for i in panel["invert"]]
    require(len(probes) == len(polarity), "one polarity required per measurement")
    model = {"circuit": circuit, "optics": optics}[panel["domain"]]
    return ["".join(str(bit ^ flip) for bit, flip in zip(row, polarity, strict=True))
            for row in model(panel["apparatus"], panel["hypotheses"], probes)]


def partition(rows):
    by_signature = {}
    for i, row in enumerate(rows):
        by_signature.setdefault(row, []).append(i)
    return tuple(tuple(group) for group in by_signature.values())


class Planner:
    """States are sets of indistinguishability classes under the complete menu."""

    def __init__(self, rows):
        require(bool(rows) and all(len(r) == len(rows[0]) and set(r) <= {"0", "1"}
                                   for r in rows), "expected a nonempty binary matrix")
        self.rows = rows
        self.groups = partition(rows)
        self.all = frozenset(range(len(self.groups)))
        self.positive = [frozenset(i for i, g in enumerate(self.groups) if rows[g[0]][j] == "1")
                         for j in range(len(rows[0]))]
        self.values = {}
        self.weights = {frozenset(): 0}

    def mass(self, state):
        if state not in self.weights:
            self.weights[state] = sum(len(self.groups[i]) for i in state)
        return self.weights[state]

    def force(self, state, k, j, omit=None):
        yes = self.positive[j] & state
        left = self.best(state - yes, k - 1, omit)
        right = self.best(yes, k - 1, omit)
        return left[0] + right[0], left[1] + right[1] + self.mass(state), j

    def best(self, state, k, omit=None):
        if len(state) <= 1:
            return self.mass(state), 0, None
        if k == 0:
            return 0, 0, None
        if omit is not None:
            col = self.positive[omit]
            if col.isdisjoint(state) or col >= state:
                omit = None
        key = state, k, omit
        if key not in self.values:
            # Voluntary failure costs nothing. A constant test cannot improve it.
            answer = 0, 0, None
            for j, col in enumerate(self.positive):
                if j == omit or col.isdisjoint(state) or col >= state:
                    continue
                if len(state) == 2:
                    # Any split here certifies all rows with a single query.
                    answer = self.mass(state), self.mass(state), j
                    break
                if k == 1:
                    # Only a singleton class on either branch can score.
                    yes = col & state
                    if len(yes) == 1:
                        win = self.mass(yes)
                    elif len(yes) == len(state) - 1:
                        win = self.mass(state - yes)
                    else:
                        continue
                    cost = self.mass(state)
                else:
                    win, cost, _ = self.force(state, k, j, omit)
                if win > answer[0] or (win == answer[0] and cost < answer[1]):
                    answer = win, cost, j
            self.values[key] = answer
        return self.values[key]

    def replay(self, budget):
        """Replay the selected policy against actual rows, including stopping."""
        won, paths = [], []
        for i, row in enumerate(self.rows):
            surviving = self.all
            path = []
            while len(path) < budget:
                j = self.best(surviving, budget - len(path))[2]
                if j is None:
                    break
                path.append(j)
                surviving = frozenset(c for c in surviving
                                      if self.rows[self.groups[c][0]][j] == row[j])
            if len(surviving) == 1:
                won.append(i)
            paths.append(path)
        return won, paths

    def fixed(self, budget):
        """Enumerate fixed subsets and optimize stopping along a shared order."""
        cells = {(): (self.all,)}
        depth = [None] * len(self.groups)
        top = -1
        best_sets = []
        for size in range(min(budget, len(self.positive)) + 1):
            for subset in itertools.combinations(range(len(self.positive)), size):
                if subset:
                    col = self.positive[subset[-1]]
                    cells[subset] = tuple(child for cell in cells[subset[:-1]]
                                          for child in (cell - col, cell & col) if child)
                solved = frozenset(next(iter(g)) for g in cells[subset] if len(g) == 1)
                for i in solved:
                    if depth[i] is None:
                        depth[i] = size
                count = self.mass(solved)
                if count > top:
                    top, best_sets = count, []
                if count == top:
                    best_sets.append((subset, solved))

        # For a final solved set W, the active mass after any prefix is fixed
        # regardless of order. Stopping is allowed on success or certain failure.
        costs = {}

        def schedule(prefix, winners):
            if not prefix:
                return 0, ()
            key = prefix, winners
            if key not in costs:
                choices = []
                for end, j in enumerate(prefix):
                    prior = prefix[:end] + prefix[end + 1:]
                    cost, order = schedule(prior, winners)
                    active = sum(self.mass(g) for g in cells[prior]
                                 if len(g) > 1 and not winners.isdisjoint(g))
                    choices.append((cost + active, order + (j,)))
                costs[key] = min(choices)
            return costs[key]

        cost, order = min((schedule(p, w) for p, w in best_sets),
                          key=lambda z: (z[0], len(z[1]), z[1]))
        # Release this recursive closure's partition cache before the next arm.
        del schedule
        depths = [None] * len(self.rows)
        for d, group in zip(depth, self.groups):
            for i in group:
                depths[i] = d
        return {
            "fixed_count": top, "fixed_cost": cost, "fixed_order": list(order),
            "fixed_subset": sorted(order), "shortest_subset": list(best_sets[0][0]),
            "min_depth": depths, "reachable": sum(d is not None for d in depths),
        }

    def solve(self, budget, slot=None):
        natural(budget)
        count, cost, choice = self.best(self.all, budget)
        roots = [self.force(self.all, budget, j) for j in range(len(self.positive))] if budget else []
        won, paths = self.replay(budget)
        require((len(won), sum(map(len, paths))) == (count, cost), "policy replay mismatch")
        result = {
            "rows": self.rows, "classes": len(self.groups),
            "count": count, "cost": cost, "chosen_root": choice,
            "root_scores": [x for x, _, _ in roots],
            "root_costs": [y for _, y, _ in roots],
            "best_roots": [j for x, _, j in roots if x == count],
            "certified": won, "paths": paths, **self.fixed(budget),
        }
        require(result["fixed_count"] <= count <= result["reachable"], "inconsistent bounds")
        if slot is not None:
            natural(slot, len(self.positive))
            n, c, _ = self.best(self.all, budget, slot)
            result["never"] = {"count": n, "cost": c}
            result["first"] = {"count": roots[slot][0], "cost": roots[slot][1]} if roots else None
        return result


def law(rows, indices):
    """All one- and two-probe laws via counts of 1 and 11."""
    cols = [{i for i in indices if rows[i][j] == "1"} for j in range(len(rows[0]))]
    return [len(c) for c in cols] + [len(a & b) for a, b in itertools.combinations(cols, 2)]


def matching(matrices, slot):
    base, left, right = (matrices[key] for key in ("base", "left", "right"))
    groups = partition(left)
    require(groups == partition(right), "unequal full response partitions")
    require(len(groups) > len(partition(base)), "no strict refinement")
    for name, matrix in matrices.items():
        if name != "base":
            require([s[:slot] + s[slot + 1:] for s in matrix] == base, f"{name} alters base")
    if "control" in matrices:
        control = matrices["control"]
        require(partition(control) == partition(base), "control changes resolution")
        require(sum(r[slot] == "1" for r in left) == sum(r[slot] == "1" for r in control),
                "control has a different marginal")
    priors = {"rows": list(range(len(left))), "distinct": [g[0] for g in groups]}
    for size in sorted(set(map(len, groups))):
        priors[f"size_{size}"] = [g[0] for g in groups if len(g) == size]
    for name, indices in priors.items():
        require(law(left, indices) == law(right, indices), f"marginals differ under {name}")
    return {name: len(indices) for name, indices in priors.items()}


def family_matrices(family):
    base, additions = family["base"], family["arms"]
    pos = natural(family["slot"], len(base["probes"]) + 1)
    shared = simulate(base)
    # Simulate each extra measurement once, using its own serialized polarity.
    extra = simulate(dict(base, probes=[p for p, _ in additions.values()],
                          invert=[i for _, i in additions.values()]))
    panels = {"base": shared}
    for j, name in enumerate(additions):
        require(name in ("left", "right", "control"), f"unexpected arm {name}")
        panels[name] = [r[:pos] + e[j] + r[pos:] for r, e in zip(shared, extra, strict=True)]
    return panels, pos


def check_columns(matrices, stored):
    require(matrices.keys() == stored.keys(), "unexpected archived arms")
    for name, rows in matrices.items():
        require(len(stored[name]) == len(rows[0]), f"{name} width mismatch")
        for j, value in enumerate(stored[name]):
            natural(value, 1 << len(rows))
            for i, row in enumerate(rows):
                require(int(row[j]) == ((value >> i) & 1),
                        f"response mismatch in {name}, row {i}, probe {j}")


def solve_record(record, archived=True):
    if "family" in record:
        matrices, slot = family_matrices(record["family"])
        panel = record["family"]["base"]
    else:
        panel = record["panel"]
        matrices, slot = {"random": simulate(panel)}, None
    budget, n = record["budget"], len(panel["hypotheses"])
    require(record.get("domain", panel["domain"]) == panel["domain"], "wrong domain")
    require(record.get("n", n) == n, "wrong number of candidates")
    if archived:
        check_columns(matrices, record["columns"])
    out = {"id": record["id"], "domain": panel["domain"], "budget": budget, "n": n}
    if slot is not None:
        out.update(slot=slot, matched=matching(matrices, slot))
    arms = {name: Planner(rows).solve(budget, slot if name != "base" else None)
            for name, rows in matrices.items()}
    out["arms"] = arms
    if slot is not None and budget:
        left, right = arms["left"], arms["right"]
        require(left["never"] == right["never"], "unequal optima without the added probe")
        if "control" in arms:
            base = arms["base"]
            require(arms["control"]["never"] == dict(count=base["count"], cost=base["cost"]),
                    "control without its added probe must recover base")
        shared = max(a + b for a, b in zip(left["root_scores"], right["root_scores"], strict=True))
        out.update(shared_best_sum=shared, gap=left["count"] + right["count"] - shared)
    return out


def optical_pair(name, directory):
    halves = [json.loads((directory / f"{name}-{phase}.json").read_bytes())
              for phase in ("plus", "minus")]
    left, right = halves
    require(len(left["probes"]) == len(right["probes"]), "unequal optical menu lengths")
    differences = [i for i in range(len(left["probes"]))
                   if any(left[k][i] != right[k][i] for k in ("probes", "invert"))]
    require(len(differences) == 1, "expected one changed detector")
    pos, = differences
    arms = {}
    for label, panel in zip(("left", "right"), halves):
        arms[label] = [panel[k].pop(pos) for k in ("probes", "invert")]
    require(left == right, "differences outside changed detector")
    return {"id": name, "budget": 4, "family": {"base": left, "slot": pos, "arms": arms}}


def summarize(records, label, pin=None, selected=None, expected_n=None, archived=True, quiet=False,
              expected_result=None):
    totals = {}
    seen = set()
    output_hash = hashlib.sha256()
    bits = disjoint = processed = 0
    for line, record in enumerate(records, 1):
        name = record["id"]
        require(name not in seen, f"repeated ID {name}")
        seen.add(name)
        if selected and name not in selected:
            continue
        try:
            result = solve_record(record, archived)
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise ValueError(f"{label}, line {line}, {name} — {e}") from e
        processed += 1
        disjoint += result.get("gap", 0) > 0
        for arm, panel in result["arms"].items():
            bits += result["n"] * len(panel["rows"][0])
            sums = totals.setdefault(arm, Counter())
            sums["rows"] += result["n"]
            for field in ("count", "cost", "fixed_count", "fixed_cost", "reachable"):
                sums[field] += panel[field]
            for constraint in ("first", "never"):
                if panel.get(constraint):
                    sums[constraint] += panel[constraint]["count"]
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
        output_hash.update(encoded.encode("utf-8"))
        if not quiet:
            sys.stdout.write(encoded)
    require(processed > 0, "no matching records")
    if selected:
        require(selected <= seen, f"missing IDs {sorted(selected - seen)}")
    if expected_n is not None:
        require(len(seen) == expected_n, f"{label} has {len(seen)} records, expected {expected_n}")
    summary = dict(file=str(label), sha256=pin, records=len(seen), processed=processed,
                   bits=bits, disjoint=disjoint, arms=totals, results_sha256=output_hash.hexdigest())
    require(not expected_result or summary["results_sha256"] == expected_result,
            f"{label} output hash mismatch, got {output_hash.hexdigest()}")
    print(json.dumps(summary, sort_keys=True), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--examples", action="store_true", help="solve Fork and Crossing")
    parser.add_argument("--sha256", action="append", help="repeat once per file, in argument order")
    parser.add_argument("--results-sha256", action="append", help="pin output digest per input")
    parser.add_argument("--count", type=int, action="append", help="pin total records per file")
    parser.add_argument("--id", action="append", help="restrict to these IDs in each file")
    parser.add_argument("--summary-only", action="store_true", help="suppress per-ID output")
    args = parser.parse_args()
    if bool(args.files) == args.examples:
        parser.error("supply files or --examples")
    for pins in (args.sha256, args.count):
        if pins and len(pins) != len(args.files):
            parser.error("provide one pin per input file")
    if args.results_sha256 and len(args.results_sha256) != (len(args.files) or 1):
        parser.error("provide one results digest per input")
    selected = set(args.id or ())
    if args.examples:
        directory = Path(__file__).resolve().parents[1] / "examples" / "optics"
        examples = (optical_pair(name, directory) for name in ("fork", "crossing"))
        summarize(examples, "optics", selected=selected, archived=False, quiet=args.summary_only,
                  expected_result=args.results_sha256 and args.results_sha256[0])
    for i, path in enumerate(args.files):
        with path.open("rb") as f:
            pin = hashlib.file_digest(f, "sha256").hexdigest()
            require(not args.sha256 or args.sha256[i] == pin, f"{path} SHA-256 mismatch, got {pin}")
            f.seek(0)
            stream = gzip.GzipFile(fileobj=f) if path.suffix == ".gz" else f
            summarize(map(json.loads, stream), path, pin, selected,
                      args.count[i] if args.count else None, quiet=args.summary_only,
                      expected_result=args.results_sha256 and args.results_sha256[i])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, IndexError, TypeError, EOFError) as exc:
        raise SystemExit(f"replication failed — {exc}") from exc
