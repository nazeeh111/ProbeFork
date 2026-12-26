"""Reconstruct the two losses using integer decision trees or replay physical fixtures."""

import argparse
import json
from pathlib import Path

from .examples import PILOTS, PROFILES, SEED, TIE, capacity, placement
from .prices import calculate, require, validate
from .witness import run_capacity, run_placement


def cases():
    outputs = {}
    for h, r in ((3, 4), (3, 8), (4, 4), (4, 8), (5, 4), (5, 9)):
        cols = capacity(h, r)
        k = 1 << h
        count = validate(k+r, cols, False)
        if r >= 8:
            require(count == k+r, "duplicate response")
        values = calculate(k+r, cols, h)
        require(values["public"][0] == 2*k-4 and values["assisted"][0] == 2*k-3
                and values["transferred"] == [0, 0], "capacity", h, r)
        outputs[h, r] = dict(names=k+r, tests=len(cols)-2, words=count, **values)
    histogram = calculate(16, SEED, 3, census=True)
    require(histogram.total() == 157500, "incomplete program count")
    require({(x, y, n) for (x, y), n in histogram.items() if x >= 12 or y >= 13}
            == {(0, 13, 2), (12, 12, 30)}, "full programs")
    require(validate(16, TIE, False) == 16, "degenerate tie example")
    tie = calculate(16, TIE, 3)
    require(tie["public"] == tie["assisted"] == [14, 96] and
            tie["transferred"] == [0, 14], "tie sensitivity")
    four = calculate(16, SEED, 4)
    require(four["public"][0] == four["assisted"][0] == four["transferred"][1] == 26,
            "extra measurement")
    traces = [run_capacity(h, r) for h in range(3, 10) for r in (4, 5, 8, 9, 16, 19)]
    return dict(tie=tie, policies=traces, controls={f"{h}/{r}": s for (h, r), s in outputs.items()},
                seed_four=four, seed_three=[[x, y, n] for (x, y), n in sorted(histogram.items())])


def placements():
    wanted = {(d, j, t) for d in range(5) for t in range(d % 2, 5-d, 2) for j in range(t+1)}
    require({tuple(row[:3]) for row in PROFILES} == wanted and len(PROFILES) == len(wanted),
            "profile list")
    found = []
    for d, j, t, cols in PROFILES:
        validate(16, cols, True)
        values = calculate(16, cols, 3, paired=True)
        require(values["profile"] == [d, j, t], "profile mismatch")
        hist = calculate(16, cols, 3, paired=True, census=True)
        require(hist.total() == 157500 and max(map(sum, hist)) == values["common"],
                "complete programs")
        require(all(abs(a-b) <= 4 and (a-b) % 2 == 0 for a, b in hist), "contrast")
        found.append(values)
    extended = {}
    for h in range(3, 7):
        n = 12*h-16
        cols = placement(h)
        validate(n, cols, True)
        values = calculate(n, cols, h, paired=True)
        require(values["profile"] == [0, 4, 4] and values["common"] == 12, "width")
        extended[h] = values
    pilots = {}
    for label, cols in PILOTS.items():
        validate(16, cols, True)
        pilots[label] = calculate(16, cols, 3, paired=True)
        require(pilots[label]["profile"][1] > 0, "pilot conflict")
    mandatory = [run_placement(h) for h in range(3, 11)]
    return dict(required=mandatory, profiles=found, growing=extended, pilots=pilots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", action="store_true")
    parser.add_argument("--print", action="store_true", help="emit fresh JSON")
    args = parser.parse_args()
    if args.devices:
        from .hardware import verify
        filename, result = "physical.json", verify()
    else:
        filename, result = "exact.json", dict(capacity=cases(), swaps=placements())
    output = json.dumps(result, indent=1)+"\n"
    if args.print:
        print(output, end="")
    else:
        require(Path(__file__).with_name(filename).read_text() == output, "receipt", filename)
        print("Reproduced", filename)


if __name__ == "__main__":
    main()
