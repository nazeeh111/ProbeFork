#!/usr/bin/env python3
"""Check an optical panel from its geometry alone using the Python standard library.

Independently expand intensity in pair displacements and, on request, solve a
small adaptive experiment tree by exhaustive partitioning of the response rows.
"""

from __future__ import annotations

import argparse
import json
from cmath import exp, pi
from collections import Counter
from functools import cache
from itertools import combinations
from pathlib import Path

_COS = (1, 0, -1, 0)


def _integer(value, allowed) -> bool:
    return type(value) is int and value in allowed


def _detector(probe: dict) -> tuple[int, int, int, int, int]:
    u, v, cut = probe["u"], probe["v"], probe["cut"]
    a, b = probe["ref"]
    if not (_integer(u, range(4)) and _integer(v, range(4)) and (u or v)):
        raise ValueError("Expected a nonzero detector pixel modulo four")
    if not (_integer(a, range(-3, 4)) and _integer(b, range(-3, 4))) or a * b:
        raise ValueError("Reference must be zero or one signed quadrature")
    if type(cut) is not int or cut < 0:
        raise ValueError("Invalid comparator cut")
    return u, v, a, b, cut


def _response(sites, detector) -> int:
    u, v, a, b, cut = detector
    # A real wave has phase 0. Represent a positive imaginary reference by
    # phase -1 in units of -pi/2. Ordered cross terms then include the
    # interference and the reference's self-term without a special case.
    rays = [(u * x + v * y, w) for x, y, w in sites]
    if a or b:
        rays.append((0, a) if a else (-1, b))
    power = sum(w * t * _COS[(p - q) % 4] for p, w in rays for q, t in rays)
    return int(2 * power > 2 * cut + 1)


def _grating(panel):
    """Direct complex sum, independent of any cancellation or stripe identity."""
    setup=panel["apparatus"]
    period=setup["period"]
    if panel["domain"]!="optics" or type(period) is not int or period<4 or period&(period-1):
        raise ValueError("expected a grating with power-of-two period")
    roots=[exp(-2j*pi*i/period) for i in range(period)]
    rows=[]
    for mask in panel["hypotheses"]:
        holes={(x,y) for x,y,w in mask["sites"] if w==1 and
               0<=x<period*setup["stripes"] and 0<=y<period}
        if len(holes)!=period*setup["stripes"] or len(holes)!=len(mask["sites"]):
            raise ValueError("invalid grating")
        bits=[]
        for probe,invert in zip(panel["probes"],panel["invert"],strict=True):
            field=sum(roots[(x*probe["u"]+y*probe["v"])%period] for x,y in sorted(holes))
            intensity=abs(field+complex(*probe["ref"]))**2
            if abs(intensity-round(intensity))>1e-4:
                raise ValueError("measured intensity off the integer grid")
            bits.append(int(intensity>probe["cut"]+0.5)^invert)
        rows.append(bits)
    return rows


def replay(panel: dict) -> list[list[int]]:
    """Compute the bit matrix with one row per mask, including detector polarity."""
    setup = panel["apparatus"]
    if setup.get("geometry")=="grating":
        return _grating(panel)
    if panel["domain"] != "optics" or not _integer(setup["period"], (4,)):
        raise ValueError("Expected a quarter-grid optical panel")
    radius = setup["radius"]
    if not _integer(radius, (2, 4)):
        raise ValueError("Invalid mask radius")
    detectors = [_detector(p) for p in panel["probes"]]
    flips = panel["invert"]
    if (
        not detectors
        or len(detectors) != len(flips)
        or not all(_integer(flip, (0, 1)) for flip in flips)
    ):
        raise ValueError("Each detector requires one binary polarity")
    rows = []
    for mask in panel["hypotheses"]:
        sites = mask["sites"]
        on_grid = range(-radius, radius + 1)
        if not sites or not all(
            _integer(x, on_grid) and _integer(y, on_grid) and _integer(w, (-1, 1))
            for x, y, w in sites
        ):
            raise ValueError("Invalid signed aperture")
        if len({(x, y) for x, y, _ in sites}) != len(sites):
            raise ValueError("Repeated aperture position")
        rows.append([_response(sites, d) ^ f for d, f in zip(detectors, flips)])
    if not rows:
        raise ValueError("Expected at least one mask")
    return rows


def _blocks(rows):
    classes = {}
    for i, row in enumerate(rows):
        classes.setdefault(tuple(row), []).append(i)
    return list(classes.values())


def solve(rows: list[list[int]], budget: int) -> dict:
    """Count fully certified masks under every possible first measurement."""
    if type(budget) is not int or budget < 0:
        raise ValueError("Budget must be a nonnegative integer")
    queries = range(len(rows[0]))

    def branches(live, query):
        left = tuple(i for i in live if rows[i][query] == 0)
        right = tuple(i for i in live if rows[i][query] == 1)
        return left, right

    @cache
    def value(live, remaining):
        if not live or all(rows[i] == rows[live[0]] for i in live):
            return len(live)
        if remaining == 0:
            return 0
        return max(
            value(left, remaining - 1) + value(right, remaining - 1)
            for q in queries
            for left, right in (branches(live, q),)
            if left and right
        )

    all_masks = tuple(range(len(rows)))
    best = value(all_masks, budget)
    counts = []
    if budget:
        for q in queries:
            counts.append(
                sum(value(child, budget - 1) for child in branches(all_masks, q))
            )
    return {
        "blocks": _blocks(rows),
        "optimum": best,
        "root_counts": counts,
        "best_first": [j for j, c in enumerate(counts) if c == best],
    }


def compare(left: dict, right: dict, budget: int) -> dict:
    """Compare panels which share all but one detector and solve all three menus."""
    for field in ("domain", "apparatus", "hypotheses"):
        if left[field] != right[field]:
            raise ValueError(f"Panels differ in {field}")
    a, b = replay(left), replay(right)
    if len(a[0]) != len(b[0]) or len(a[0]) < 2:
        raise ValueError("Expected two panels with the same number of probes")
    changed = [
        j
        for j in range(len(a[0]))
        if left["probes"][j] != right["probes"][j]
        or left["invert"][j] != right["invert"][j]
    ]
    if len(changed) != 1:
        raise ValueError("Expected exactly one changed detector")
    (slot,) = changed
    old = [j for j in range(len(a[0])) if j != slot]
    base = solve([[r[j] for j in old] for r in a], budget)
    la, lb = solve(a, budget), solve(b, budget)

    def counts(rows, indices):
        return Counter(tuple(row[j] for j in (*indices, slot)) for row in rows)

    first_difference = next(
        (
            sorted((*indices, slot))
            for k in range(3)
            for indices in combinations(old, k)
            if counts(a, indices) != counts(b, indices)
        ),
        None,
    )
    # Give each distinct response pattern one vote, irrespective of how many
    # candidate masks produce that pattern. Check the same two-way constraints.
    patterns_a = set(map(tuple, a))
    patterns_b = set(map(tuple, b))
    matched_patterns = all(
        counts(patterns_a, idx) == counts(patterns_b, idx)
        for k in range(2)
        for idx in combinations(old, k)
    )
    return {
        "masks": len(a),
        "changed": slot,
        "budget": budget,
        "original": base,
        "left": la,
        "right": lb,
        "same_refinement": la["blocks"] == lb["blocks"]
        and la["blocks"] != base["blocks"],
        "matched_through_pairs": first_difference is None or len(first_difference) == 3,
        "matched_through_pairs_by_signature": matched_patterns,
        "first_difference_through_triples": first_difference,
        "common_first": sorted(set(la["best_first"]) & set(lb["best_first"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--compare", type=Path, help="Panel with one changed detector")
    parser.add_argument("--budget", type=int, help="Also solve the adaptive tree")
    args = parser.parse_args()
    try:
        panel = json.loads(args.panel.read_text(encoding="utf-8"))
        if args.compare is not None:
            if args.budget is None:
                parser.error("--compare requires a budget")
            other = json.loads(args.compare.read_text(encoding="utf-8"))
            report = compare(panel, other, args.budget)
        else:
            rows = replay(panel)
            report = {"rows": rows}
            if args.budget is not None:
                report.update(solve(rows, args.budget))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
