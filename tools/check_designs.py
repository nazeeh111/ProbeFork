"""Record cross-study overlap and the exact scope of the detector substitution.

Uses only the Python standard library. Equality of seed integers across
different generators need not mean equality of panels. Compare the response
tables themselves with a conservative binary isomorphism invariant.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "tools/netlists/evidence"
NEW = ROOT / "results/incentives/data"


def records(f):
    with gzip.open(f, "rt", encoding="utf-8") as rows:
        for s in rows:
            yield json.loads(s)


def invariant(cols):
    words = [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(16)]
    rows = sorted(sorted((x ^ y).bit_count() for x in words) for y in words)
    return sha256(json.dumps([len(cols), rows], separators=(",", ":")).encode()).hexdigest()


def compare():
    readout = json.loads((EXTERNAL / "readouts.json").read_text())
    visited = set()
    nominal = set()
    seeds = set()
    panels = 0
    changed = Counter()
    unchanged = Counter()
    crossed = {}
    for row in records(EXTERNAL / "coverage.jsonl.gz"):
        crossed.setdefault(row["id"], []).append(row["budget"])
    for name in [*readout, "priority_encoder"]:
        for d in records(EXTERNAL / (name + ".jsonl.gz")):
            seeds.add(d["seed"])
            for cols in d["columns"].values():
                panels += 1
                nominal.add(invariant(cols))
            if not d.get("capability"):
                continue
            for arm in d["columns"]:
                if arm not in ("ordinary", "left", "right"):
                    continue
                identity = f"{d['id']}/{arm}"
                if sorted(crossed[identity]) != [3, 4] or identity in visited:
                    raise ValueError("detector roster")
                visited.add(identity)
                if d["capability"]["sentinel"] != readout[name]["diagnostic"]:
                    changed[name] += 1
                else:
                    unchanged[name] += 1
    if visited != set(crossed) or len(visited) != 509:
        raise ValueError("missing or extraneous comparisons")

    cohorts = {}
    for name in ("fresh", "homometric"):
        data = list(records(NEW / (name + ".jsonl.gz")))
        same_seed = 0
        overlap = 0
        comparisons = 0
        for row in data:
            same_seed += int(row["seed"] in seeds)
            for arm, cols in row["columns"].items():
                sig = invariant(cols)
                if sig != row["invariants"][arm]:
                    raise ValueError("panel invariant")
                comparisons += 1
                overlap += int(sig in nominal)
        cohorts[name] = dict(
            families=len(data),
            panels=comparisons,
            same_seed_number=same_seed,
            overlapping_panel_invariants=overlap,
        )
    return dict(
        netlist_panels=panels,
        netlist_seed_numbers=len(seeds),
        fresh_vs_external=cohorts,
        detectors=len(visited),
        stimulus_changed_by_design=changed,
        stimulus_unchanged_by_design=unchanged,
        stimulus_changed=sum(changed.values()),
    )


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True, indent=2))
