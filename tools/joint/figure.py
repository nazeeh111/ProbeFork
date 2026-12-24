"""Render an optional vector chart from the exact 24-row proof archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .manifest import RELEASE, check


def chart_data(folder):
    cases = json.loads((folder / "conflict/profiles.json").read_text())
    (case,) = [c for c in cases if c["rows"] == 24]
    evidence = case["devices"]["menus"]
    a, b = evidence["left"], evidence["right"]
    full = a["witnesses"]["full"]["total"]
    fixed = max((v["counts"] for v in case["fixed"]), key=lambda t: t[1] - t[2])
    strong = b["witnesses"]["right"]["total"]
    adaptive = a["witnesses"]["left"]["total"]
    stopped = b["voluntary_optimum"]
    check(full == b["witnesses"]["full"]["total"], "different reference")
    check(fixed == strong and stopped == a["voluntary_optimum"], "changed panel")
    return [
        ("Resolve every class", "Both", full),
        ("Best fixed reward", "Both", fixed),
        ("Best adaptive reward", "B", strong),
        ("Best adaptive reward", "A", adaptive),
        ("Best with early stops", "Both", stopped),
    ]


def make(folder):
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.hashsalt": "joint24",
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
        }
    )
    figure = Figure(figsize=(9.4, 3.56), dpi=100, facecolor="white")
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 940)
    ax.set_ylim(356, 0)
    ax.set_axis_off()
    ink, gray, sea, red = "#162E3B", "#435E6C", "#006C5A", "#A64522"

    def label(x, y, text, *, size=10, weight="normal", color=ink, align="left"):
        ax.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=align,
            va="center",
        )

    def mark(x, y, kind):
        color = (sea, red, "#DAE3E5")[kind]
        ax.add_patch(
            Rectangle((x - 6.5, y - 9), 13, 18, facecolor=color, edgecolor="none")
        )
        if kind == 1:
            ax.plot(
                [x - 3.2, x + 3.2], [y + 5.5, y - 5.5], color="white", linewidth=1.1
            )
        elif kind == 2:
            ax.plot([x - 3, x + 3], [y, y], color="#74909A", linewidth=0.9)

    label(
        16,
        20,
        "A higher reward can mean fewer verified diagnoses",
        size=14.0,
        weight="bold",
    )
    label(
        16,
        46,
        "Constructed pair   /   24 candidate mechanisms   /   five tests   /   budget of four purchases",
        size=9.6,
        color=gray,
    )
    for x, y in (
        (16, "Experiment rule"),
        (217, "Menu"),
        (713, "Verified"),
        (801, "Available"),
        (893, "Reward"),
    ):
        label(
            x,
            86,
            y,
            size=9.1,
            weight="bold",
            color=gray,
            align="left" if x == 16 else "center",
        )
    for i, (x, value) in enumerate(
        ((282, "Verified"), (403, "Rejected"), (526, "Unresolved"))
    ):
        mark(x, 86, i)
        label(x + 13, 86, value, size=9.1, color=gray)
    for y in (104, 249, 295):
        ax.axhline(y, xmin=0.017, xmax=0.983, color="#BFCED2", linewidth=0.78)
    ax.add_patch(Rectangle((12, 211), 916, 35, facecolor="#EFF7F5", edgecolor="none"))
    for i, (name, menu, (available, verified, rejected)) in enumerate(
        chart_data(folder)
    ):
        y = (123, 158, 193, 228, 272)[i]
        check(available == verified + rejected, "unexpected off-support report")
        reward = verified - rejected
        weight = "bold" if i == 3 else "normal"
        label(16, y, name, size=9.6, weight=weight)
        label(217, y, menu, size=9.5, align="center", weight=weight)
        for j in range(24):
            kind = 0 if j < verified else (1 if j < available else 2)
            mark(282 + 16 * j, y, kind)
        label(713, y, str(verified), size=10.0, align="center", weight=weight)
        label(801, y, str(available), size=10.0, align="center", weight=weight)
        label(
            893,
            y,
            f"{reward:+d}" if reward else "0",
            size=10.3,
            align="center",
            weight="bold",
            color=sea,
        )
    label(
        16,
        315,
        "Each strip groups trials by outcome. Available counts what an ideal reader can prove on the same observations.",
        size=9.0,
        color=gray,
    )
    label(
        16,
        337,
        "Reward totals +1 per valid diagnosis, −1 per rejected report and 0 per valid unresolved report.",
        size=9.0,
        color=gray,
    )
    return figure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path, default=RELEASE)
    args = p.parse_args()
    fig = make(args.folder)
    kind = args.out.suffix.lower()
    metadata = {"Title": "The fixed-reader incentive conflict"}
    if kind == ".pdf":
        metadata["CreationDate"] = None
    elif kind == ".svg":
        metadata["Date"] = None
    fig.savefig(args.out, metadata=metadata, dpi=170)


if __name__ == "__main__":
    main()
