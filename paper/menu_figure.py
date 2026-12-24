"""Regenerate the exact finite example in the article and README."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path

os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from probefork import Panel, Oracle, LeafOracle

ROOT = Path(__file__).resolve().parents[1]
INK = "#162e3b"
LIGHT = "#8d9ca1"
MUTED = "#526773"
MINT = "#007866"
RUST = "#a64522"
LINE = "#cad5d7"


def prepare():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "axes.edgecolor": LINE,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": INK,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig, stem):
    folder = ROOT / "paper/figures"
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    images = ROOT / "docs/images"
    images.mkdir(exist_ok=True, parents=True)
    fig.savefig(images / (stem + ".png"), dpi=225)
    plt.close(fig)


def partitions(table, rule):
    return sorted(Counter(rule(v) for v in table.rows()).values())


def menus():
    prepare()
    panels = [
        Panel.from_dict(json.loads((ROOT / f"examples/optics/information-{side}.json").read_text()))
        for side in ("plus", "minus")
    ]
    a, b = (p.compile() for p in panels)
    masks = panels[0].as_dict()["hypotheses"]
    for width in range(6):
        for js in combinations(range(5), width):

            def project(v):
                return tuple(v[j] for j in js)

            assert partitions(a, project) == partitions(b, project)

    def fixed_proof(v):
        return v[0], v[1], v[3]

    def fixed_size(v):
        return v[0], v[1], v[4]

    def adaptive_proof(v):
        return v[0], v[4], v[1 if v[0] == v[4] else 2]

    def adaptive_size(v):
        return v[0], v[4], v[2 if v[0] == v[4] else 1]

    p0 = partitions(b, fixed_proof)
    p1 = partitions(a, adaptive_proof)
    u0 = partitions(b, fixed_size)
    u1 = partitions(a, adaptive_size)
    assert (p0.count(1), p1.count(1)) == (Oracle(b).value(3).solved, Oracle(a).value(3).solved)
    assert (sum(z * z for z in u0), sum(z * z for z in u1)) == (
        LeafOracle(b, "size").solve(3)[0],
        LeafOracle(a, "size").solve(3)[0],
    )

    # A point coordinate system makes the graphic readable at its printed size.
    W, H = 519, 281
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def text(x, y, s, sz=8.3, c=INK, w="normal", ha="left", **opts):
        return ax.text(x, y, s, fontsize=sz, color=c, fontweight=w, va="center", ha=ha, **opts)

    def line(x, y, X, Y, col=LINE, scale=0.6):
        ax.plot([x, X], [y, Y], color=col, lw=scale, solid_capstyle="butt")

    def dot(x, y, r, color, on=True):
        ax.add_patch(
            Circle(
                (x, y), r, fc=color if on else "white", edgecolor=color if on else LIGHT, lw=0.72
            )
        )

    def strip(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))

    text(4, 10, "One detector changes", 11.3, w="bold")
    text(4, 26, "Mask", 7.7, MUTED)
    xs = [50, 70, 90, 110, 136, 160]
    for x, k in zip(xs, ("a", "b", "c", "d", "e A", "e B"), strict=True):
        text(x, 26, k, 8.3, MINT if k == "e A" else RUST if k == "e B" else INK, "bold", "center")
    line(4, 34, 171, 34)
    for i, (ra, rb) in enumerate(zip(a.rows(), b.rows(), strict=True)):
        y = 42 + 13.1 * i
        if ra[-1] != rb[-1]:
            strip(125, y - 6.55, 22, 13.1, "#dff1ed")
            strip(149, y - 6.55, 22, 13.1, "#fae9df")
        if i and i % 4 == 0:
            line(4, y - 6.55, 171, y - 6.55, "#e1e7e9")
        text(16, y, str(i), 7.8, MUTED, ha="right", family="DejaVu Sans Mono")
        holes = {(x, z) for x, z, _ in masks[i]["sites"]}
        for u in range(-2, 3):
            for v in range(-2, 3):
                is_open = (u, v) in holes
                strip(
                    29 + u * 2 - 0.78, y - v * 2 - 0.78, 1.56, 1.56, INK if is_open else "#dbe2e4"
                )
        for j, (x, val) in enumerate(zip(xs, (*ra, rb[-1]), strict=True)):
            color = INK if j < 4 else MINT if j == 4 else RUST
            dot(x, y, 2.8, color, bool(val))
    line(4, 246, 171, 246)
    dot(9, 259, 2.8, INK)
    text(17, 259, "1", 8, MUTED)
    dot(35, 259, 2.8, INK, False)
    text(43, 259, "0", 8, MUTED)
    text(69, 259, "A", 8.3, MINT, "bold")
    text(80, 259, "+2i", 8, MUTED)
    text(116, 259, "B", 8.3, RUST, "bold")
    text(127, 259, "−2i", 8, MUTED)
    text(4, 274, "Only the first four masks change bit.", 7.7, MUTED)
    line(184, 4, 184, 277)
    text(199, 10, "Three readings, two different objectives", 11.2, w="bold")
    text(199, 26, "Each stack is one final group. Each dot is one mask.", 8.6, MUTED)
    line(199, 34, 515, 34)
    text(199, 49, "Maximize certified masks", 9.75, w="bold")
    text(514, 49, "Count", 8, MUTED, "bold", "right")
    text(199, 65, "A mask is certified only when it is alone.", 8.55, MUTED)

    def cells(y, values, value, color, only):
        text(199, y, "Adaptive A" if only else "Fixed or B", 8.65, color, "bold")
        for j, s in enumerate(values):
            x = 283 + 21 * j
            for z in range(s):
                shade = color if (s == 1 or y > 147) else "#95a9b2"
                dot(x, y + 7 * (z - (s - 1) / 2), 2.72, shade)
        text(514, y, value, 11, color, "bold", "right")

    cells(89, p0, f"{p0.count(1)} / 16", RUST, False)
    cells(119, p1, f"{p1.count(1)} / 16", MINT, True)
    line(199, 139, 515, 139)
    text(199, 154, "Minimize the remaining group size", 9.75, w="bold")
    text(514, 154, "Mean", 8, MUTED, "bold", "right")
    text(199, 170, "A group of size s is reached with probability s / 16.", 8.55, MUTED)
    cells(194, u0, f"{sum(z * z for z in u0) / 16:.2f}", RUST, False)
    cells(224, u1, f"{sum(z * z for z in u1) / 16:.2f}", MINT, True)
    line(199, 246, 515, 246)
    text(199, 259, "The best fixed batch works equally well on both menus.", 8.22, INK)
    text(199, 274, "Only A improves when the last test can depend on earlier bits.", 8.22, INK)
    save(fig, "menus")


if __name__ == "__main__":
    menus()
