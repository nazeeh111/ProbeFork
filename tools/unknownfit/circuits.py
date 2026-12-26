"""Re-execute every training probe with sixteen specimen lanes in parallel."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from hashlib import sha256
from operator import and_, or_, xor

from . import DATA, PLAN, STUDY, TRAIN, digest, require

ONES = 65535
GATE = {"and": and_, "or": or_, "xor": xor}


def encoding(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return sha256(encoding(value).encode()).hexdigest()


def words(columns):
    return tuple(sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(16))


def invariant(table):
    distance = sorted(sorted((x ^ y).bit_count() for y in table) for x in table)
    return identity([7, distance])


def evaluate(family):
    """Broadcast each input bit, then force the corresponding faulty lanes at each gate."""
    base = family["base"]
    chip = base["apparatus"]
    faults = base["hypotheses"]
    width = chip["inputs"]
    require(base["domain"] == "circuit" and width == 8 and len(faults) == 16, "circuit")
    require(len(chip["gates"]) == 36, "gate count")
    ones, zeros = [0]*44, [0]*44
    for i, hypothesis in enumerate(faults):
        site, value = hypothesis["site"], hypothesis["stuck"]
        require(width <= site < len(ones) and value in (0, 1), "stuck fault")
        (ones if value else zeros)[site] |= 1 << i

    def probe(p, flip):
        v = p["vector"]
        require(0 <= v < 256 and flip in (0, 1), "stimulus")
        y = [ONES if (v >> k) & 1 else 0 for k in range(width)]
        for j, (gate, u, w) in enumerate(chip["gates"], start=width):
            require(0 <= u < j and 0 <= w < j and gate in GATE, "gate topology")
            signal = GATE[gate](y[u], y[w])
            y.append((signal | ones[j]) & ~zeros[j])
        return y[p["wire"]] ^ (ONES if flip else 0)

    common = [probe(p, f) for p, f in zip(base["probes"], base["invert"], strict=True)]
    k = family["slot"]
    require(len(common) == 6 and 0 <= k <= 6, "probe bank")
    pair = []
    for side in ("left", "right"):
        columns = common.copy()
        columns.insert(k, probe(*family["arms"][side]))
        pair.append(tuple(columns))
    return tuple(pair)


def check(record):
    family = record["family"]
    base = family["base"]
    system = identity([base["apparatus"], sorted(base["hypotheses"], key=encoding)])
    require(system == record["system"], "training apparatus identifier")
    pair = evaluate(family)
    tables = tuple(map(words, pair))
    signatures = set()
    for side, columns, predictions in zip(("left", "right"), pair, tables, strict=True):
        require(list(columns) == record["columns"][side], "training prediction", side)
        masks = {min(c, c ^ ONES) for c in columns}
        require(0 not in masks and len(masks) == 7, "repeated or constant probes")
        signature = invariant(predictions)
        require(signature == record["invariants"][side], "training invariant")
        signatures.add(signature)
    x, y = pair
    slot = family["slot"]
    require(x[slot] not in (y[slot], ONES ^ y[slot]), "ineffective setting")
    require(all((a & x[slot]).bit_count() == (b & y[slot]).bit_count()
                for a, b in zip(x, y, strict=True)), "two-probe match")
    left, right = tables
    require(all((a == b) == (c == d) for a, c in zip(left, right, strict=True)
                for b, d in zip(left, right, strict=True)), "full partitions")
    common = {w & ~(1 << slot) for w in left}
    require(len(common) < len(set(left)), "probe did not refine base partition")
    return system, signatures, pair


def training():
    """Decode just the training archive, returning the two seven-test matrices in file order."""
    require(digest(STUDY / "PROTOCOL.md") == PLAN, "plan changed")
    require(digest(DATA) == TRAIN, "training data changed")
    systems, signatures, out = set(), set(), []
    slots = Counter()
    with gzip.open(DATA, "rb") as stream:
        for i, line in enumerate(stream):
            record = json.loads(line)
            require(record["id"] == f"train-{i:05d}" and record["mode"] == "train", "sequence")
            system, keys, pair = check(record)
            require(system not in systems and keys.isdisjoint(signatures), "training overlap")
            systems.add(system)
            signatures.update(keys)
            out.append(pair)
            slots[record["family"]["slot"]] += 1
    require(len(out) == 1024, "training size")
    return out, {
        "systems": len(systems), "settings": 2*len(out),
        "binary_predictions": 2*16*7*len(out),
        "columns": identity(out),
        "changed_slot_counts": [slots[k] for k in range(7)],
        "distinct_panel_invariants": len(signatures),
    }


if __name__ == "__main__":
    print(json.dumps(training()[1], indent=2, sort_keys=True))
