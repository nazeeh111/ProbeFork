"""One-device deadline envelopes, completion laws and finite shared-budget bounds."""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np

from probefork import DepthLaw

from .menu_figure import INK, LINE, MINT, MUTED, ROOT, RUST, plt, prepare, save

BLUE = "#275d87"


def deadline_data():
    data = json.loads((ROOT / "results/audit/pooled.json").read_text())["pooled"]
    a, b = data["a"], data["b"]
    if not a["forced"] == b["forced"]:
        raise ValueError("one-device opening curves changed")
    one = [0] + list(map(max, a["forced"]))
    fast = DepthLaw(tuple(a["optimal"][0]))
    slow = max((DepthLaw(tuple(c)) for c in b["optimal"]), key=lambda x: x.variance)
    if (fast.mean, slow.mean) != (Fraction(113, 24), Fraction(114, 24)):
        raise ValueError("unexpected mean")
    z = Fraction(24, 25)

    def moment(hist):
        return sum(v * z**i for i, v in enumerate(hist)) / sum(hist)

    discounted = max(map(moment, b["histograms"]))
    sizes = (600, 1200, 2400, 4800, 9600)
    lower, upper = [], []
    for n in sizes:
        budget = 227 * n // 48
        lower.append(fast.through(n, budget))
        upper.append(discounted**n / z**budget)
    if lower[-1] - upper[-1] <= Fraction(981556791806, 10**12):
        raise ArithmeticError("expected a strict finite separation")
    return (
        one,
        fast.counts,
        slow.counts,
        sizes,
        [float(p) for p in lower],
        [float(p) for p in upper],
    )


def deadline():
    prepare()
    scores, fast, slow, n, lower, upper = deadline_data()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.45, 2.95))
    fig.subplots_adjust(left=0.054, right=0.975, bottom=0.185, top=0.76, wspace=0.265)
    for ax, x, first, second in (
        (left, 0.009, "One device", "Cases identified within the budget, out of 24"),
        (
            right,
            0.533,
            "One deadline for all devices",
            "Bounds on the probability of identifying every mask",
        ),
    ):
        fig.text(x, 0.93, first, fontsize=10.4, weight="bold", color=INK)
        fig.text(x, 0.853, second, fontsize=8.2, color=MUTED)
        for name, spine in ax.spines.items():
            spine.set_visible(name == "bottom")
        ax.grid(axis="y", color=LINE, linewidth=0.6)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_axisbelow(True)
        ax.set_yticks(np.arange(5) * 6 if ax is left else np.arange(5) * 25)
    x = np.arange(1, 7)
    left.set(xlim=(0.48, 6.55), ylim=(0, 25.6), xticks=x)
    left.bar(x, scores[1:], width=0.7, color="#c9dcea", linewidth=0)
    left.scatter(
        x - 0.105, np.cumsum(fast)[1:], s=18, marker="o", color=MINT, clip_on=False, zorder=3
    )
    left.scatter(
        x + 0.105, np.cumsum(slow)[1:], s=17, marker="s", color=RUST, clip_on=False, zorder=3
    )
    left.set_xlabel("Available readings", labelpad=4)
    left.text(0.61, 22.7, "Best at each deadline", color=BLUE, weight="bold", fontsize=8.2)
    left.annotate(
        "Both instruments",
        xy=(4.04, 11.8),
        xytext=(0.61, 19.65),
        fontsize=8.2,
        color=BLUE,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.75),
    )
    for y, mark, label, col in [
        (15.85, "o", "A · one tree", MINT),
        (13.1, "s", "B · one tree", RUST),
    ]:
        left.scatter(0.7, y, marker=mark, color=col, s=16)
        left.text(0.95, y, label, color=col, va="center", fontsize=8.2)
    xx = np.arange(len(n))
    right.set(xlim=(-0.18, 4.21), ylim=(0, 105), xticks=xx)
    right.set_xticklabels([f"{k:,}" for k in n])
    right.set_xlabel("Independent devices", labelpad=4)
    right.set_yticklabels([f"{25 * i}%" for i in range(5)])
    for ary, mark, col in [(lower, "o", MINT), (upper, "s", RUST)]:
        right.plot(xx, 100 * np.asarray(ary), color=col, lw=1.45, marker=mark, markersize=4)
    right.text(2.04, 79.8, "A · lower bound", weight="bold", color=MINT, fontsize=8.35)
    right.text(0.30, 15.0, "B · upper bound", weight="bold", color=RUST, fontsize=8.35)
    right.annotate(
        "",
        xy=(3.99, 97.4),
        xytext=(3.99, 4.9),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.85),
    )
    right.text(3.84, 54.4, "Gap over", ha="right", va="center", fontsize=8.4, color=INK)
    right.text(
        3.84, 45.2, "98.15 points", ha="right", va="center", fontsize=8.6, color=INK, weight="bold"
    )
    save(fig, "deadline")
