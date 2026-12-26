"""Native circuit, field and response-matching checks."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from tools.unknowncheck.inputs import digest
from tools.unknowncheck.physical import chip, distance, light, system

from .forest import classes, require, verify_swap, word_table
from .sampler import challenge, forced


def combine(raw):
    base = raw["base"]
    require(
        set(raw) == {"base", "slot", "arms", "alternative"}
        and set(raw["arms"]) == {"left", "right", "control"},
        "missing configurations",
    )
    require(
        len(base["probes"]) == len(base["invert"]) == 6 and len(base["hypotheses"]) == 16,
        "device size",
    )
    extras = (raw["arms"]["left"], raw["arms"]["right"], raw["alternative"], raw["arms"]["control"])
    probes, reverse = zip(*extras, strict=True)
    require(
        all(type(t) is int and t in (0, 1) for t in (*base["invert"], *reverse)), "bad polarity"
    )
    panel = dict(base, probes=[*base["probes"], *probes], invert=[*base["invert"], *reverse])
    require(len({digest(p) for p in panel["probes"]}) == 10, "repeated physical probe")
    return panel


def apparatus(panel, spec):
    require(spec["domain"] == panel["domain"], "wrong native domain")
    mode = spec["mode"]
    apparatus = panel["apparatus"]
    probes = panel["probes"]
    if panel["domain"] == "circuit":
        n = apparatus["inputs"]
        require(n == (10 if mode == "structure" else 8), "input width")
        require(
            all(p["wire"] == apparatus["out"] for p in probes[:6])
            and all(n <= p["wire"] < apparatus["out"] for p in probes[6:]),
            "wrong channel",
        )
        for fault in panel["hypotheses"]:
            if mode == "mechanism":
                require(
                    set(fault) == {"site", "pin", "source"}
                    and fault["pin"] in (0, 1)
                    and 0 <= fault["source"] < fault["site"]
                    and fault["source"] not in apparatus["gates"][fault["site"] - n][1:],
                    "incorrect rewiring",
                )
            else:
                require(
                    set(fault) == {"site", "stuck"} and fault["stuck"] in (0, 1),
                    "incorrect stuck fault",
                )
    else:
        require(apparatus == dict(period=4, radius=4 if mode == "structure" else 2), "optical grid")
        require(all(any(p["ref"]) for p in probes[6:]), "expected calibrated offsets")
        masks = [m["sites"] for m in panel["hypotheses"]]
        counts = {len(mask) for mask in masks}
        negatives = {sum(v < 0 for _, _, v in mask) for mask in masks}
        require(len(counts) == 1 and counts <= ({12} if mode == "structure" else {6, 7, 8}), "area")
        require(
            len(negatives) == 1 and negatives <= ({1, 2} if mode == "mechanism" else {0}),
            "optical sign",
        )


def validate(row, spec):
    raw = row["placement"]
    panel = combine(raw)
    apparatus(panel, spec)
    configuration = panel["domain"]
    words = chip(panel) if configuration == "circuit" else light(panel)
    columns = row["columns"]
    require(
        set(columns) == set(row["invariants"]) == {"base", "x", "y", "z", "control"},
        "table inventory",
    )
    e = raw["slot"]
    require(type(e) is int and 0 <= e <= 6, "changed slot")
    require(len(columns["base"]) == 6, "base width")
    tables = {k: word_table(v) for k, v in columns.items()}
    for key in columns:
        curr = columns[key]
        if key != "base":
            require(
                len(curr) == 7 and curr[:e] + curr[e + 1 :] == columns["base"], "inconsistent base"
            )
        cuts = {min(x, x ^ 65535) for x in curr}
        require(0 not in cuts and len(cuts) == len(curr), "redundant reading")
        require(distance(tables[key], len(curr)) == row["invariants"][key], "response signature")
    combined = [*columns["base"], *(columns[k][e] for k in ("x", "y", "z", "control"))]
    require(words == word_table(combined), "physical prediction")
    require(system(raw["base"]) == row["system"], "apparatus identity")
    arms = tuple(tables[k] for k in "xyz")
    verify_swap(arms, e)
    old, refined = classes(tables["base"]), classes(arms[0])
    require(old == classes(tables["control"]) and old != refined, "control or refinement")
    require(len({t.bit_count() for t in combined[-4:]}) == 1, "unbalanced additions")
    for arm in arms[1:]:
        require(
            any(sum((arms[0][i] >> e & 1) - (arm[i] >> e & 1) for i in block) for block in old),
            "exchangeable arm",
        )
    for i, j in combinations(range(7), 2):
        mask = (1 << i) | (1 << j)
        histograms = [
            Counter((arm[k] & mask, len(block)) for block in refined for k in block) for arm in arms
        ]
        require(histograms[0] == histograms[1] == histograms[2], "stratified pair counts")
    direct = [list(forced((columns["x"], columns[t]))) for t in "yz"]
    require(row["forced"] == direct and challenge(*direct) > 0, "opening challenge")
    return panel, words


def icarus(panels, reference):
    """Run independent Icarus netlists in the checked local simulator."""
    from tools.verilog_replay import _simulate

    require(len(panels) == len(reference), "circuit inventory")
    for i in range(0, len(panels), 8):
        out = _simulate(panels[i : i + 8])
        for matrix, words in zip(out, reference[i : i + 8], strict=True):
            packed = tuple(sum(v << k for k, v in enumerate(row)) for row in matrix)
            require(packed == words, "HDL mismatch", i)
    return 16 * 10 * len(panels)
