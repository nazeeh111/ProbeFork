"""Locate the first loss of public value on every affected archived Plan tree."""

import gzip
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path

from .measurements import ROOT, check, designs


def losses(words, tree):
    cols = [sum(1 << i for i, x in enumerate(words) if x & (1 << j)) for j in range(7)]

    def stop(live):
        return live.bit_count() if ((live & 65535) | (live >> 16)).bit_count() == 1 else 0

    @cache
    def choices(live, h):
        prices = {-1: stop(live)}
        if h:
            for j, col in enumerate(cols):
                a, b = live & col, live & ~col
                if a and b:
                    prices[j] = max(choices(a, h - 1).values()) + max(choices(b, h - 1).values())
        return prices

    def visit(live, h, node, history):
        options = choices(live, h)
        optimum = max(options.values())
        action = tree[node] if h else -1
        if options[action] < optimum:
            best = tuple(j for j, q in options.items() if q == optimum)
            yield history, live.bit_count(), action, best, options[action], optimum
        if action != -1:
            for answer in (0, 1):
                child = (live & cols[action]) if answer else (live & ~cols[action])
                yield from visit(child, h - 1, 2 * node + 1 + answer, (*history, (action, answer)))

    result = list(visit(2**32 - 1, 4, 0, ()))
    choices.cache_clear()
    return result


def input_radius(family):
    """Per-channel perturbation radius in native units with thresholds fixed."""
    base = family["base"]
    probes = [*base["probes"], family["arms"]["left"][0], family["arms"]["right"][0]]
    distance = min(
        abs(2 * (row["values"][q["channel"]] - row["values"][q["minus"]]) - q["twice_cut"])
        for row in base["hypotheses"]
        for q in probes
    )
    return Fraction(distance, 4 * base["apparatus"]["scale"])


def main():
    marks = json.loads(Path(__file__).with_name("margins.json").read_bytes())
    observed = Counter()
    radius = {}
    with gzip.open(ROOT / "results/archival/replay.jsonl.gz") as stream:
        for (item, words), line in zip(designs(), stream, strict=True):
            record = json.loads(line)
            key = item["id"]
            check(record["id"] == key, "design order")
            source = item["domain"]
            margin = input_radius(item["family"])
            radius[source] = min(radius.get(source, margin), margin)
            if key not in marks:
                continue
            rem = record["runs"]["4"]
            cases = Counter()
            for label in marks[key]["fits"]:
                trace = rem["traces"][rem["lookup"][label]]
                verdict = losses(words, trace["tree"])
                check(len(verdict) == 1, "multiple losses")
                history, _, action, _, after, before = verdict[0]
                check(
                    before - after == rem["limits"]["public"] - trace["public"].bit_count() == 1,
                    "value did not telescope",
                )
                observed[(len(history) + 1, action == item["family"]["slot"])] += 1
                cases.update(verdict)
            print(key, dict(cases))
    check(radius == {"airfoil": Fraction(1, 400), "iras": Fraction(69, 40000)}, "input margins")
    print("Strict per-channel radii", radius)
    check(observed == {(1, False): 1, (2, True): 48, (3, False): 14}, "decision positions")


if __name__ == "__main__":
    main()
