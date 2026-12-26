"""Recompute the decision bounds and independently re-execute installed devices."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from probefork import DepthChallenge, UnknownOracle
from tools.readergap.prices import calculate, require, rows, validate


def tables(k):
    design = DepthChallenge(k)
    combined = design.joint_table()
    n, cols = combined.n, combined.columns
    ordinary, (x, y, z, control) = cols[:-4], cols[-4:]
    for alt in (y, z):
        validate(n, (*ordinary, x, alt, control), False)
    actual = {arm: design.tables(arm) for arm in "AB"}
    for arm, alt in zip("AB", (y, z), strict=True):
        require(tuple(t.columns[-1] for t in actual[arm]) == (x, alt), "arm ordering")
        require(all(t.columns[:-1] == ordinary for t in actual[arm]), "ordinary columns")
    a, b = (rows((*ordinary, v), n) for v in (y, z))
    require(Counter(a) == Counter(b), "reading law")
    width = len(ordinary)
    changed = Counter(row[:-1] for row, other in zip(a, b, strict=True) if row != other)
    require(changed == {w: 2 for w in changed} and len(changed) == 1 << k, "support")
    require(sum(1 for row in a if row[:-1] in changed) == 2*len(changed), "extra names")
    # Test every batch containing e through order k, including every answer.
    # A batch without e is identical between the two arrangements.
    outcomes = batches = 0
    for t in range(k):
        for indices in combinations(range(width), t):
            batches += 1
            codes = [sum(bit[j] << r for r, j in enumerate(indices)) for bit in a]
            for bit in (0, 1):
                one = Counter(codes[i] for i in range(n)
                              if x >> i & 1 == bit or y >> i & 1 == bit)
                two = Counter(codes[i] for i in range(n)
                              if x >> i & 1 == bit or z >> i & 1 == bit)
                require(one == two, ("distinct name counts", indices, bit))
                outcomes += 1 << t
    result = calculate(n, cols, k+1, paired=True)
    prices = design.prices()
    require(result["common"] == prices["shared"], "common tree")
    require(result["openings"] == [list(prices["forced"][i]) for i in "AB"], "forced tests")
    require(result["profile"] == [0, 2 << k, 2 << k], "different loss")
    if k <= 3:
        for settings in (2, 3, 5):
            test = DepthChallenge(k, settings)
            for arm in "AB":
                oracle = UnknownOracle(test.tables(arm), target="specimen")
                actual_prices = tuple(v.solved for v in oracle.q(k+1))
                require(test.openings(arm) == actual_prices, "setting count", settings)
    return dict(order=k, names=n, swapped_cells=len(changed), tests=width+1,
                batches=batches, outcomes=outcomes, actions=result["openings"],
                common_tree=result["common"], common_opening_loss=prices["loss"],
                observations=sha256(json.dumps(cols).encode()).hexdigest())


def device(k, kind):
    from tools import optical_replay, verilog_replay
    design = DepthChallenge(k)
    a, b = design.families(kind)
    base = a.base.as_dict()
    require(base == b.base.as_dict(), "base changed")
    require(a.left.as_dict() == b.left.as_dict(), "shared version changed")
    require(a.control.as_dict() == b.control.as_dict(), "control changed")
    require(len({str(w) for w in base["hypotheses"]}) == design.names, "missing specimen")
    for p in (a.left, a.right, b.right, a.control):
        raw = p.as_dict()
        for key in ("probes", "invert"):
            base[key].append(raw[key][-1])
    if kind == "grating":
        xy = {(r["u"], r["v"]) for r in base["probes"][-4:-1]}
        require(len(xy) == 1, "detector moved")
    reference = design.joint_table()
    predictions = rows(reference.columns, reference.n)
    runner = optical_replay if kind == "grating" else verilog_replay
    actual = runner.replay(base)
    require(actual == [list(row) for row in predictions], "measurement replay")
    return dict(order=k, device=kind, names=reference.n, readings=reference.n*reference.m,
                sha256=sha256(json.dumps(actual).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", action="store_true")
    parser.add_argument("--print", action="store_true")
    opt = parser.parse_args()
    if opt.devices:
        results = [device(k, kind) for k in (2, 3) for kind in ("circuit", "grating")]
    else:
        results = [tables(k) for k in range(2, 6)]
    if opt.print:
        print(json.dumps(results, sort_keys=True, indent=2))
    else:
        receipt = Path(__file__).with_name("devices.json" if opt.devices else "values.json")
        require(json.loads(receipt.read_text(encoding="utf8")) == results, "stale results")
        print("Verified", len(results), "devices" if opt.devices else "decision tables")
