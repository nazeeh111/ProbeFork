"""Draw the article from raw apparatuses, exact prices and retained evaluations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch

from demo.evidence import example
from paper.menu_figure import INK, LINE, MUTED, plt, prepare, Circle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = "#f3f6f5"
TEAL = "#006956"
PALE = "#dcf1e9"
RUSSET = "#98401c"
SAND = "#fbe9dd"
BLUE = "#245f87"


def save(fig, stem):
    directory = HERE/"figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory/f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(ROOT/"docs/images"/f"{stem}.png", dpi=210)
    plt.close(fig)


def table(name):
    with (ROOT/name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def opening():
    pair = example()
    apertures = pair.initial.base.as_dict()["hypotheses"]
    tables = pair.tables()
    observed = ((1, 1), (4, 0), (2, 0))
    assert pair.initial.slot == 2
    assert all(tables[k].survivors(observed[:2]) == 18 for k in "xyz")
    assert [tables[k].survivors(observed) for k in "xyz"] == [2, 2, 16]
    prices = pair.check()
    fig = plt.figure(figsize=(7.52, 3.08))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 752), ylim=(308, 0))
    ax.axis("off")

    def text(x, y, msg, size=8.7, color=INK, bold=False, align="left"):
        ax.text(x, y, msg, va="center", ha=align, color=color, fontsize=size,
                weight="bold" if bold else "normal")

    def box(x, y, w, h, color, r=4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    linewidth=0, facecolor=color))

    def line(x, y, u, v):
        ax.plot((x, u), (y, v), color=LINE, lw=.7)

    text(1, 13, "Two surviving masks", 10, bold=True)
    text(1, 35, "Test 1 gave 1. Test 4 gave 0.", 8.5, MUTED)
    line(211, 3, 211, 170)
    for i, j in enumerate((1, 4)):
        x = 1+102*i
        holes = {(a, b) for a, b, v in apertures[j]["sites"] if v == 1}
        box(x, 57, 86, 86, INK)
        for u in range(-2, 3):
            for v in range(-2, 3):
                present = (u, v) in holes
                ax.add_patch(Circle((x+43+15.8*u, 100-15.8*v), 5.1 if present else 1.65,
                                    color="#b1f1d9" if present else "#506977", linewidth=0))
        text(x+43, 159, f"Mask {j}", bold=True, align="center")

    text(234, 13, "What test 2 would read", 10, bold=True)
    text(234, 35, "Only its second setting changes.", 8.5, MUTED)
    for i, k in enumerate("xyz"):
        x = 344+44*i
        text(x, 65, k.upper(), 8.6, MUTED, True, "center")
        for row, j in enumerate((1, 4)):
            y = 100+41*row
            v = tables[k].read(j, 2)
            box(x-19, y-17, 38, 34, PALE if v == 0 else PAPER)
            text(x, y, str(v), 11, TEAL if v == 0 else MUTED, v == 0, "center")
            if not i:
                text(234, y, f"Mask {j}", bold=True)
    line(472, 3, 472, 170)

    text(494, 13, "Test 2 gives 0", 10, bold=True)
    text(494, 35, "Which conclusion follows?", 8.5, MUTED)
    for i, (tag, heading, msg, color, ground) in enumerate((
        ("A", "Mask 1 is certain", "X and Y both imply mask 1.", TEAL, PALE),
        ("B", "A permanent tie", "X implies mask 1, Z implies mask 4.", RUSSET, SAND),
    )):
        y = 79+61*i
        box(494, y-18, 36, 36, ground)
        text(512, y, tag, 11, color, True, "center")
        text(541, y-10, heading, 9.2, color, True)
        text(541, y+11, msg, 8.1, MUTED)
    line(1, 183, 750, 183)
    text(1, 204, "Best yield by first test", 9.8, bold=True)
    text(1, 228, "Public identifications among", 8.6, MUTED)
    text(1, 247, "32 trials, with two further", 8.6, MUTED)
    text(1, 266, "measurements available.", 8.6, MUTED)
    for i, (row, accent, fill) in enumerate(zip(prices, (TEAL, RUSSET), (PALE, SAND))):
        y = 239+40*i
        text(229, y, "Setup "+"AB"[i], 9, accent, True)
        for j, score in enumerate(row):
            x = 329+65*j
            winner = score == max(row)
            if not i:
                text(x, 204, f"Test {j}", 8.4, MUTED, False, "center")
            box(x-28, y-17, 56, 34, fill if winner else PAPER)
            text(x, y, score, 10.3, accent if winner else INK, winner, "center")
    save(fig, "evidence")


def style(ax):
    for key, spine in ax.spines.items():
        spine.set_visible(key == "bottom")
    ax.tick_params(length=0, pad=4, labelsize=8)
    ax.set_axisbelow(True)


def reader_loss():
    import json
    prepare()
    with np.load(ROOT/"results/unknown/reference/aperture.npz") as data:
        residual = {k: data["specimen"]-data[k] for k in ("high", "cheap_high", "low")}
    keep = json.loads((ROOT/"tools/unknownavoid/records/summary.json").read_bytes())
    totals = keep["cohorts"]["aperture"]["paired_counts"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.52, 2.95))
    fig.subplots_adjust(left=.07, bottom=.175, right=.985, top=.735, wspace=.51)
    for ax in (left, right):
        style(ax)
    left.set_title("Losses among assisted optima", loc="left", pad=33,
                   weight="bold", fontsize=9.5)
    left.grid(axis="y", linewidth=.55, color=LINE)
    left.set(xlim=(.5, 12.3), ylim=(0, 322), yticks=(0, 75, 150, 225, 300),
             xticks=(1, 2, 4, 6, 8, 10, 12))
    left.set_xlabel("Public wins lost out of 32, at least", fontsize=8.3)
    left.text(0, 1.18, "Number of instruments among 320", fontsize=8.2,
              transform=left.transAxes, color=MUTED)
    threshold = np.arange(1, 13)
    for k, label, color, marker in (("low", "Worst", RUSSET, "o"),
                                    ("cheap_high", "Best cheap", BLUE, "s"),
                                    ("high", "Best", TEAL, "D")):
        n = (residual[k][None, :] >= threshold[:, None]).sum(1)
        left.step(threshold, n, where="post", color=color, lw=1.4)
        left.plot(threshold, n, color=color, marker=marker, markersize=3.1,
                  linestyle="none", label=label)
    left.legend(loc="lower left", bbox_to_anchor=(-.025, 1.013), ncol=3,
                borderaxespad=0, handletextpad=.3, columnspacing=.65, handlelength=.95,
                frameon=False, fontsize=7.8)
    right.set_title("Remove the uncertain test", loc="left", pad=33,
                    weight="bold", fontsize=9.5)
    right.text(0, 1.18, "Public identifications (%)", transform=right.transAxes,
               fontsize=8.2, color=MUTED)
    right.grid(axis="x", linewidth=.55, color=LINE)
    right.set(xlim=(13, 34), ylim=(5.7, -.7), xticks=(15, 20, 25, 30))
    right.set_yticks(np.arange(6), ["Untrained", "Masked", "Assisted", "Public",
                                    "Replan", "Exact"])
    for i, k in enumerate(("initial", "masked", "assisted", "specimen", "replan", "dp")):
        entry = totals[k]
        x, y = [100*entry[f]/entry["worlds"] for f in ("wins", "ordinary_wins")]
        right.hlines(i, x, y, color=BLUE, lw=1.1)
        right.scatter(y, i, color="white", edgecolor=BLUE, s=37, linewidth=1.2, zorder=3)
        right.scatter(x, i, color=TEAL, s=13, zorder=4)
    right.set_xlim(9.8, 33.8)
    right.set_xticks([10, 15, 20, 25, 30])
    for pos, label, filled in ((.015, "All seven", True), (.47, "Six common", False)):
        right.scatter(pos, 1.079, transform=right.transAxes, clip_on=False, s=24,
                      color=TEAL if filled else "white", edgecolor=TEAL if filled else BLUE)
        right.text(pos+.053, 1.079, label, transform=right.transAxes, va="center", fontsize=8)
    right.set_xlabel("Same systems and model weights", fontsize=8.3)
    save(fig, "reader-loss")


def placement():
    prepare()
    records = {r["policy"]: r for r in table("results/placement/tables/summary.csv")
               if r["cohort"] == "aperture"}
    copies = table("results/refinement/copies.csv")
    common = 100*float(records["shared"]["specimen"])
    exact = 100*float(records["specimen"]["specimen"])
    labels = {"initial": "Untrained", "previous": "Earlier public", "near": "One step",
              "next": "Two steps", "masked": "Masked", "replan": "Replan",
              "net": "Network", "sample": "Sample", "plan": "Plan", "hand": "Hand"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.52, 3.45))
    fig.subplots_adjust(left=.119, bottom=.16, right=.976, top=.762, wspace=.31)
    for ax, name in zip((left, right), ("What does the first test buy?",
                                       "Only the setting labels change"), strict=True):
        style(ax)
        ax.set_title(name, loc="left", weight="bold", pad=37, fontsize=9.5)
        ax.text(0, 1.177, "Public identifications (%)", transform=ax.transAxes,
                fontsize=8.1, color=MUTED)
    left.set(xlim=(10.8, 36.92), ylim=(9.65, -.65), xticks=(12, 18, 24, 30, 36))
    left.set_yticks(range(len(labels)), labels.values())
    left.grid(axis="x", color=LINE, linewidth=.45, alpha=.65)
    left.axvspan(common, exact, color=PALE, zorder=-2)
    left.axvline(common, color=RUSSET, lw=1.1, ls=(0, (3.2, 2.2)))
    for i, key in enumerate(labels):
        x, y = [100*float(records[key][k]) for k in ("specimen", "continuation")]
        left.plot([x, y], [i, i], color=BLUE, lw=1.05)
        left.scatter(y, i, color="white", edgecolor=BLUE, s=43, linewidth=1.1, zorder=3)
        left.scatter(x, i, color=TEAL, s=14, zorder=4)
    left.set_xlabel("Common opening limit   %.2f%%" % common, color=RUSSET, fontsize=8.2)
    for pos, label, filled in ((.02, "Deployed", True), (.415, "Optimal follow-up", False)):
        left.scatter(pos, 1.081, transform=left.transAxes, clip_on=False, s=24,
                     color=TEAL if filled else "white", edgecolor=TEAL if filled else BLUE)
        left.text(pos+.05, 1.081, label, transform=left.transAxes, va="center", fontsize=8)

    right.set(xticks=[0, 1, 2, 4], xticklabels=["1", "2", "4", "16"],
              xlim=(-.16, 4.16), ylim=(25.5, 36.73), yticks=[26, 28, 30, 32, 34, 36])
    right.set_xlabel("Copies per setting  (log scale)", fontsize=8.2)
    right.grid(axis="y", linewidth=.5, color=LINE)
    right.axhline(common, color=RUSSET, lw=.94, ls=(0, (3.2, 2.2)))
    right.axhspan(common, exact, color=PALE, zorder=-2)
    for k, name, color, marker in (("plan", "Plan", TEAL, "D"),
                                   ("sample", "Sample", BLUE, "s"),
                                   ("hand", "Hand", INK, "o")):
        obs = sorted((int(row["copies"]), float(row["rate"])) for row in copies
                     if row["policy"] == k)
        assert [v for v, _ in obs] == [1, 2, 4, 16]
        right.plot([0, 1, 2, 4], [100*v for _, v in obs], color=color, lw=1.35,
                   marker=marker, ms=3.9, markeredgecolor="white", markeredgewidth=.45,
                   label=name)
    right.legend(loc="lower left", bbox_to_anchor=(-.02, 1.019), fontsize=7.8,
                 borderaxespad=0, handletextpad=.35, columnspacing=1.17,
                 handlelength=1.3, ncol=3, frameon=False)
    save(fig, "placement")


def retest():
    """Exact frontiers on one device and the independently certified worst-case ratios."""
    from probefork import RetestView
    from tools.resetlp.__main__ import saved, verify
    from tools.retestbound.limit import enclosure

    prepare()
    b = np.arange(4, 11)
    values = [RetestView(3, int(t), design="flags").optima() for t in b]
    g = np.array([float(v.guessing) for v, _ in values])*100
    a = np.array([float(v.identified) for v, _ in values])*100
    f = np.array([float(menu[-1][0].identified) for _, menu in values])*100
    assert all(menu[0][0].guessing == v.guessing for v, menu in values)
    cases = saved()
    budgets = np.array([c["budget"] for c in cases])
    rates = [float(verify(c)[1]/(1 << (c["budget"]-3))) for c in cases]
    lower, upper = enclosure(32)
    assert upper-lower < 1e-18
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.52, 3.22))
    fig.subplots_adjust(left=.065, bottom=.19, right=.975, top=.77, wspace=.27)
    for ax, name, unit in (
        (left, "Guessing improves before proof is possible", "Eight addresses, best rate (%)"),
        (right, "How large can the advantage be?", r"Maximum proof ratio divided by $2^{b-3}$"),
    ):
        style(ax)
        ax.set_title(name, loc="left", weight="bold", pad=29, fontsize=9.35)
        ax.text(0, 1.09, unit, transform=ax.transAxes, fontsize=8.1, color=MUTED)
        ax.set_xlabel("Measurement budget  b", fontsize=8.0, labelpad=6)
        ax.grid(axis="y", color=LINE, linewidth=.45, alpha=.64)
    left.set(xlim=(3.8, 10.2), xticks=b, ylim=(-2.5, 80), yticks=(0, 20, 40, 60, 80))
    left.axvspan(4.78, 5.22, color=SAND, zorder=-2)
    for y, color, label, marker, dashed in (
        (g, BLUE, "Best guess, both classes", "o", False),
        (a, TEAL, "Proof, adaptive", "s", False),
        (f, RUSSET, "Proof, fixed", "^", True),
    ):
        left.plot(b, y, ls=(0, (3, 1.5)) if dashed else "-", color=color, lw=1.45, ms=4.4,
                  marker=marker, mec=color if dashed else "white", mfc="white" if dashed else color,
                  mew=.85 if dashed else .4)
        left.text(10, y[-1]+(-10 if label.startswith("Best guess") else 4), label,
                  ha="right", fontsize=7.7, color=color, weight="bold")
    left.text(5, 42, "62.5% correct", ha="center", fontsize=7.3, color=INK)
    left.text(5, 36, "0% proofs", ha="center", fontsize=7.3, color=INK)
    right.set(xlim=(2.78, 12.25), xticks=(3, 4, 6, 8, 10, 12), ylim=(.985, 1.187),
              yticks=(1., 1.05, 1.10, 1.15))
    right.axhline(7/6, ls=(0, (3, 2)), color=RUSSET, lw=.95)
    right.axhline(float(lower), color=TEAL, lw=.85, ls=(0, (1, 2)))
    right.plot(budgets, rates, lw=1.15, color=INK, marker="o", ms=4.6, mew=.55, mec="white")
    right.text(12.05, 1.1725, "Uniform bound  7/6", color=RUSSET, ha="right",
               fontsize=7.6, weight="bold")
    right.text(12.05, 1.127, "Limit  1.15137", color=TEAL, ha="right",
               fontsize=7.6, weight="bold")
    right.text(4.2, 1.052, "At four purchases", fontsize=7.7, color=INK)
    right.text(4.2, 1.036, "the unscaled ratio is 7/3", fontsize=7.7, color=INK, weight="bold")
    right.plot([4, 4], [1.065, 1.155], lw=.65, color=MUTED)
    save(fig, "retest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("evidence", "reader-loss", "placement", "retest"))
    args = parser.parse_args()
    prepare()
    for key, fn in (("evidence", opening), ("reader-loss", reader_loss),
                    ("placement", placement), ("retest", retest)):
        if args.only is None or args.only == key:
            fn()
            print("Rendered", key)
