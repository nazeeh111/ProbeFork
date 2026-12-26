"""Reproduce the exploratory training-only search for contradictory opening advice."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path

from . import require
from .circuits import ONES, identity, training, words


def forced(pair):
    """Maximum number of public successes on 32 worlds given each initial test."""
    left, right = pair

    def branches(a, b):
        for x, y in zip(left, right, strict=True):
            e = a & x
            f = b & y
            if (e or f) and (a != e or b != f):
                yield (e, f), (a ^ e, b ^ f)

    @cache
    def solve(a, b, available):
        successes = (a.bit_count()+b.bit_count())*int((a | b).bit_count() == 1)
        if available == 0:
            return successes
        values = (solve(*u, available-1) + solve(*v, available-1) for u, v in branches(a, b))
        return max(values, default=successes)

    roots = [solve(*one, 2)+solve(*zero, 2) for one, zero in branches(ONES, ONES)]
    require(len(roots) == 7, "constant initial test")
    solve.cache_clear()
    return roots


def variants(pair):
    """Swap right-hand rows only inside split classes of size two."""
    left, right = pair
    j, = (t for t in range(7) if left[t] != right[t])
    groups = defaultdict(int)
    original = sorted(words(right))
    for i, w in enumerate(words(left)):
        groups[w & ~(1 << j)] |= 1 << i
    balanced = sorted(g for g in groups.values()
                      if g.bit_count() == 2 and (g & left[j]).bit_count() == 1)
    require(all((g & right[j]).bit_count() == 1 for g in balanced), "not a matched pair")
    variants = []
    for bits in range(1 << len(balanced)):
        change = sum(g for k, g in enumerate(balanced) if bits & (1 << k))
        alternate = list(right)
        alternate[j] ^= change
        require(sorted(words(alternate)) == original, "response multiset")
        # All other opening features agree by invariance of the full-word
        # multisets and the unchanged common columns. This is the only
        # remaining pair of numbers, the distinct names under test j.
        name_counts = ((left[j] | alternate[j]).bit_count(),
                       (ONES ^ (left[j] & alternate[j])).bit_count())
        variants.append((change, name_counts, forced((left, alternate))))
    return j, balanced, variants


def search(ledger=None):
    catalog, _ = training()
    all_values, conflicts = [], []
    active = Counter()
    for i, pair in enumerate(catalog):
        j, groups, outcomes = variants(pair)
        if ledger is not None:
            for change, counts, values in outcomes:
                ledger.append({"source": f"train-{i:05d}", "slot": j, "blocks": groups,
                               "xor": change, "counts_high_low": list(counts),
                               "success_by_opening": values})
        active[len(groups)] += 1
        all_values.append(outcomes)
        for (a, stats_a, l), (b, stats_b, r) in combinations(outcomes, 2):
            if stats_a != stats_b:
                continue
            separate = max(l)+max(r)
            common = max(u+v for u, v in zip(l, r, strict=True))
            if separate > common:
                conflicts.append({
                    "source": f"train-{i:05d}", "slot": j, "xor": [a, b],
                    "scores_a": l, "scores_b": r, "common": common, "separate": separate,
                })
    gaps = Counter(x["separate"]-x["common"] for x in conflicts)
    chosen = max((x for x in conflicts if 0 in x["xor"]),
                 key=lambda x: x["separate"]-x["common"])
    return {
        "systems": len(catalog), "systems_by_number_of_swappable_pairs":
            {str(k): v for k, v in active.items()},
        "alignments": sum(map(len, all_values)),
        "distinct_sources_in_conflict": len({x["source"] for x in conflicts}),
        "conflict_counts_by_gap": {str(k): v for k, v in gaps.items()},
        "conflicts": conflicts, "chosen": chosen, "all_variants_sha256": identity(all_values),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--raw", type=Path, help="new gzip file for per-alignment counts")
    args = parser.parse_args()
    data = []
    records = search(data)
    body = "".join(json.dumps(x, sort_keys=True)+"\n" for x in data).encode()
    require(len(data) == records["alignments"], "raw alignment count")
    if not args.emit:
        expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
        require(records == expected, "changed alignment search")
        archive = Path(__file__).with_name("alignments.jsonl.gz")
        require(gzip.decompress(archive.read_bytes()) == body, "variant archive changed")
    if args.raw:
        with args.raw.open("xb") as output:
            output.write(gzip.compress(body, mtime=0))
    print(json.dumps(records, indent=2, sort_keys=True))
