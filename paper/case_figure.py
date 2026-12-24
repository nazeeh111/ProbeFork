"""Named cases fixed by each batch and by optimal trees in the two arms."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json

from probefork import Panel, indices
from tools.check_rows import winning_sets
from .menu_figure import ROOT, INK, MUTED, MINT, RUST, LINE, prepare, plt, save, Circle, Rectangle


def cases():
    prepare()
    panels = [
        Panel.from_dict(json.loads((ROOT / f"examples/optics/same-rows-{arm}.json").read_text()))
        for arm in ("plus", "minus")
    ]
    tables = [p.compile() for p in panels]
    triples = list(combinations(range(6), 3))

    def solve(t, js):
        words = [tuple(row[j] for j in js) for row in t.rows()]
        size = Counter(words)
        return tuple(i for i, w in enumerate(words) if size[w] == 1)

    fixed = [solve(tables[0], js) for js in triples]
    assert fixed == [solve(tables[1], js) for js in triples]
    groups = [fixed]
    for t in tables:
        wins = winning_sets(t, 3)
        maximum = max(v.bit_count() for v in wins)
        groups.append(sorted(indices(v) for v in wins if v.bit_count() == maximum))
    rows = sorted({i for js in fixed for i in js})
    assert rows == sorted({i for block in groups for js in block for i in js})
    assert [len(g) for g in groups] == [20, 1, 16]
    assert groups[1] == [(2, 5, 12, 18)]
    assert [max(map(len, g)) for g in groups] == [3, 4, 3]
    W, H = 514, 192
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def label(x, y, s, sz=8.0, c=MUTED, w="normal", ha="center", **opts):
        ax.text(x, y, s, ha=ha, va="center", fontsize=sz, color=c, fontweight=w, **opts)

    def line(x, y, X, Y, c=LINE, lw=0.6):
        ax.plot([x, X], [y, Y], color=c, lw=lw, solid_capstyle="butt")

    def strip(x, y, w, h, c):
        ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="none"))

    y0, step, left = 45, 12, 38
    positions = [[left + 10.7 * j for j in range(20)], [281], [324 + 11.7 * j for j in range(16)]]
    accents = [INK, MINT, RUST]
    label(4, 10, "Both instruments", 10, INK, "bold", "left")
    label(4, 25, "Case", 7.6, ha="left")
    label(left - 4, 25, "20 batches, in order of test indices", 8, ha="left")
    label(281, 10, "A", 10, MINT, "bold")
    label(281, 25, "1 set", 8)
    label(320, 10, "B", 10, RUST, "bold", "left")
    label(320, 25, "16 optimal adaptive sets", 8, ha="left")
    line(4, 33, 508, 33)
    line(4, 148, 508, 148)
    for j, row in enumerate(rows):
        y = y0 + step * j
        if j % 2 == 0:
            strip(4, y - 5.8, 504, 11.6, "#f1f5f6")
        label(22, y, str(row), 8.5, INK, "bold", "right")
    for i in (260, 302):
        line(i, 4, i, 187)
    for b, (block, xs, accent) in enumerate(zip(groups, positions, accents, strict=True)):
        for group, x in zip(block, xs, strict=True):
            if b == 0 and len(group) == 3:
                strip(x - 5, 36, 10, 150, "#d7e9ee")
            for j, row in enumerate(rows):
                y = y0 + step * j
                filled = row in group
                ax.add_patch(
                    Circle(
                        (x, y),
                        3.36 if filled else 0.84,
                        fc=accent if filled else "#aec1c8",
                        ec="none",
                    )
                )
    for js, x in zip(triples, positions[0], strict=True):
        for j, index in enumerate(js):
            label(
                x,
                157.5 + 10.6 * j,
                str(index),
                7.7,
                INK if js == (2, 3, 5) else MUTED,
                "bold" if js == (2, 3, 5) else "normal",
            )
    label(4, 168, "Tests", 7.6, ha="left")
    label(281, 160, "4", 11, MINT, "bold")
    label(281, 175, "solved")
    for j, x in enumerate(positions[2]):
        label(x, 159, str(j + 1), 7.4, RUST)
    label(412, 175, "Each set solves 3 cases", 8)
    save(fig, "cases")
