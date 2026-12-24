"""Plot the analytical two-gain region and measured increments at three tests."""

from fractions import Fraction
from itertools import combinations_with_replacement
import json

from probefork import DisclosureDesign

from .menu_figure import prepare, save, plt, Rectangle, INK, MINT, RUST, MUTED, LINE
from .tabulate import RESULTS

BLUE = "#275d87"


def disclosure():
    prepare()
    data = json.loads((RESULTS / "disclosure/summary.json").read_text())
    selected = {r["cohort"]: r for r in data["populations"] if r["budget"] == 3}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.48, 2.86),
                              gridspec_kw={"width_ratios": [1.03, 0.98]})
    fig.subplots_adjust(left=.074, right=.971, bottom=.184, top=.765, wspace=.51)
    for ax in (a, b):
        for key, spine in ax.spines.items():
            spine.set_visible(key == "bottom")
        ax.tick_params(axis="both", length=0, pad=3.4, labelsize=7.5)
        ax.set_axisbelow(True)
    a.set_title("Two gains with distinct responses", loc="left", pad=24, fontsize=9.35,
                fontweight="bold")
    a.text(0, 1.057, "Each dot is one order-34 design", transform=a.transAxes,
           fontsize=8.1, color=MUTED)
    a.set(xlim=(-1.5, 51), ylim=(-.35, 13.1), xticks=range(0, 51, 10))
    a.set_yticks([0, 2.5, 5, 7.5, 10, 12.5], labels=["0", "2.5", "5", "7.5", "10", "12.5"])
    a.fill([0, 0, 50], [0, 12.5, 0], c="#e6f3ef", zorder=0)
    a.grid(axis="y", color=LINE, lw=.48)
    a.plot([0, 50], [12.5, 0], color=MINT, lw=1.5)
    coords = set()
    for low, high in combinations_with_replacement(range(5, 34), 2):
        x, y = DisclosureDesign(34, low, high).gains
        if x < 0 or y < 0 or 2*x+8*y > 1:
            raise ValueError("outside the joint bound")
        coords.add((100*float(x), 100*float(y)))
    a.scatter(*zip(*sorted(coords), strict=True), s=5.0, color=BLUE, linewidth=0, zorder=3)
    x, y = [100*float(z) for z in DisclosureDesign.nearest(34, "1/5", "1/20").gains]
    a.scatter([x], [y], s=36, edgecolor="white", lw=.75, color=RUST, zorder=5)
    a.annotate(f"({x:.1f}, {y:.1f})", (x, y), xytext=(28, 9.35), color=RUST,
               arrowprops=dict(color=RUST, arrowstyle="-", shrinkB=3.5, lw=.85), fontsize=8.1)
    a.text(37, 11.28, "Outside the bound", color=MUTED, fontsize=7.8, ha="center")
    a.set_xlabel("Gain from revealing the mask (points)", fontsize=8.0, labelpad=5)
    a.set_ylabel("Extra gain from counts (points)", fontsize=7.9, labelpad=3)
    b.set_title("What helps at three tests?", loc="left", pad=24,
                fontsize=9.35, fontweight="bold")
    steps = (("mask-raw", "Mask", MINT), ("counts-mask", "Counts", BLUE),
             ("known-counts", "Setting", RUST))
    for x0, (_, label, color) in zip((0.0, .294, .639), steps, strict=True):
        b.add_patch(Rectangle((x0, 1.052), .039, .051, ec="none", fc=color,
                              transform=b.transAxes, clip_on=False))
        b.text(x0+.058, 1.078, label, transform=b.transAxes, fontsize=7.9,
               color=MUTED, va="center")
    cohorts = [("circuit", "Circuits"), ("optics", "Apertures"),
               ("new-aperture", "New apertures"), ("stress-circuit", "Circuit stress"),
               ("five", "Five tests"), ("six", "Six tests")]
    b.set(xlim=(0, 4.40), ylim=(5.65, -.63), xticks=range(5))
    b.grid(axis="x", color=LINE, lw=.48)
    b.set_yticks(range(len(cohorts)), labels=[name for _, name in cohorts])
    for i, (key, _) in enumerate(cohorts):
        entry = selected[key]
        total = 0
        for step, _, color in steps:
            v = float(100 * Fraction(entry["differences"][step]["rate"]))
            b.barh(i, v, height=.55, left=total, color=color, lw=0)
            total += v
        b.text(total+.064, i, f"{total:.2f}", va="center", color=INK, fontsize=7.7)
    b.set_xlabel("Cumulative gain over raw readings (points)", fontsize=8.0, labelpad=5)
    save(fig, "disclosure")
