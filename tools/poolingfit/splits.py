"""Check whether eligibility can change the opening average during training."""

import argparse
import gzip
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from tools.bindingfit import PROJECTION, STRICT, digest, require

from . import DESIGN, PLAN


def counts():
    require(digest(DESIGN / "PROTOCOL.md") == PLAN, "plan digest")
    require(digest(STRICT) == PROJECTION, "projection digest")
    raw, weighted, after = Counter(), Counter(), Counter()
    reps = mass = 0
    with gzip.open(STRICT, "rb") as stream:
        for row in stream:
            if row.split(None, 1)[0] != b"16":
                continue
            _, weight, x, y = map(int, row.split())
            reps += 1
            mass += weight
            for support in (x, y):
                labels = [v for v in range(32) if (support >> v) & 1]
                require(len(labels) == 16, "name count")
                columns = [sum(((v >> j) & 1) << r for r, v in enumerate(labels))
                           for j in range(5)]
                for j, a in permutations(range(5), 2):
                    for live in (columns[j], 65535 ^ columns[j]):
                        n0, n1 = (live & ~columns[a]).bit_count(), (live & columns[a]).bit_count()
                        require(n0 and n1, "ineligible second action", j, a)
                        raw[min(n0, n1)] += 1
                        weighted[min(n0, n1)] += weight
                        after[n0] += 1
                        after[n1] += 1
    require((reps, mass) == (1560, 161280), "population")
    require(sum(raw.values()) == reps*80 and sum(weighted.values()) == mass*80, "branches")

    def show(summary):
        return {str(k): v for k, v in summary.items()}

    return {
        "representatives": reps, "ordered_pairs": mass,
        "possible_second_splits": sum(raw.values()),
        "weighted_possible_second_splits": sum(weighted.values()),
        "smaller_child": show(raw), "smaller_child_weighted": show(weighted),
        "sizes_after_two_answers": show(after),
    }


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--emit", action="store_true")
    result = counts()
    if not cmd.parse_args().emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(expected == result, "eligibility evidence")
    print(json.dumps(result, sort_keys=True, indent=2))
