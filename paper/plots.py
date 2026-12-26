"""Regenerate the article figures from the checked tables and replication archive."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .menu_figure import prepare, save, plt, Rectangle, INK, MINT, RUST, MUTED, LINE
from .tabulate import read, get, contrast, RESULTS, STRESS, PLANS

PALE = "#e7f3ef"
BLUE = "#275d87"
LIGHT = "#a7c0c3"


def clean(ax):
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
    ax.tick_params(axis="both", which="both", length=0, pad=4, labelsize=8)
    ax.set_axisbelow(True)


def transfer():
    prepare()
    replicate = json.loads((RESULTS / "replication/summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.83))
    fig.subplots_adjust(left=0.185, right=0.98, bottom=0.205, top=0.78, wspace=0.18)
    for i, (ax, method, field, title) in enumerate(
        zip(
            axes,
            ("smol_init", "smol_standard"),
            ("paired_minus_initial", "paired_minus_standard"),
            ("Paired RL − initialization", "Paired RL − conventional RL"),
            strict=True,
        )
    ):
        r = contrast("optics", "smol", method)
        z = replicate["contrasts"][field]
        scores = [
            (
                list(map(float, r["by_seed"].split())),
                float(r["diff"]),
                float(r["lo"]),
                float(r["hi"]),
            ),
            (z["by_seed"], z["difference"], *z["interval_97.5"]),
        ]
        clean(ax)
        ax.set_title(title, loc="left", fontsize=10.0, pad=11, weight="bold")
        ax.set_xlim((-1.5, 45) if i == 0 else (-3.4, 6.0))
        ax.set_xticks([0, 10, 20, 30, 40] if i == 0 else [-3, 0, 3, 6])
        ax.set_ylim(-0.54, 1.51)
        ax.set_yticks([])
        ax.grid(axis="x", color=LINE, linewidth=0.55)
        ax.axvline(0, color=INK, linewidth=1)
        ax.axhline(0.47, color=LINE, lw=0.55)
        for row_id, (dots, mu, lo, hi) in enumerate(scores):
            y = 1 - row_id
            color = MINT if i == 0 else BLUE
            if not i:
                ax.text(
                    -0.069,
                    y + 0.06,
                    ["Main", "Replication"][row_id],
                    ha="right",
                    va="center",
                    fontsize=9.5,
                    weight="bold",
                    transform=ax.get_yaxis_transform(),
                )
                ax.text(
                    -0.069,
                    y - 0.15,
                    f"{len(dots)} seeds",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=MUTED,
                    transform=ax.get_yaxis_transform(),
                )
            layout = np.asarray(dots) * 100
            # Rows with similar effects occupy adjacent lanes, independent of outcome sign.
            used = [[] for _ in range(5)]
            lift = []
            space = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.036
            for x in layout:
                ix = next(
                    (j for j, xs in enumerate(used) if not any(abs(x - z) < space for z in xs)), 4
                )
                used[ix].append(x)
                lift.append([0, 1, -1, 2, -2][ix] * 0.074)
            ax.scatter(
                layout,
                np.array(lift) + y + 0.205,
                s=13.6,
                facecolor=color,
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
            center = y - 0.04
            ax.plot(
                [lo * 100, hi * 100], [center] * 2, lw=2.25, color=color, solid_capstyle="round"
            )
            ax.scatter(
                mu * 100,
                center,
                s=38,
                marker="D",
                color=color,
                edgecolor="white",
                lw=0.55,
                zorder=5,
            )
            value = f"{mu * 100:+.2f}  [{lo * 100:.2f}, {hi * 100:.2f}]".replace("-", "−")
            ax.text(
                0.5,
                y - 0.297,
                value,
                color=INK,
                fontsize=8.0,
                weight="normal",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
            )
    fig.text(
        0.58,
        0.027,
        "Change in certified cases (percentage points)",
        ha="center",
        color=MUTED,
        fontsize=8.3,
    )
    save(fig, "transfer")


def reports():
    prepare()
    fig, (ax, cal) = plt.subplots(1, 2, figsize=(7.45, 3.18))
    fig.subplots_adjust(left=0.15, right=0.965, bottom=0.19, top=0.785, wspace=0.42)
    mat = np.array(
        [
            [
                int(
                    get("confusion", cohort="optics", panel="study", budget="avg", true=i, claim=j)[
                        "count"
                    ]
                )
                for j in range(3)
            ]
            for i in range(3)
        ]
    )
    if mat.sum() != 245760:
        raise ValueError("incomplete report evidence")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    names = ["Identified", "Ambiguous", "Unresolved"]
    ax.set_yticks([2, 1, 0], names, fontsize=8)
    ax.set_xticks([0, 1, 2], ["Unique", "Tie", "Open"], fontsize=8)
    ax.tick_params(axis="both", length=0, pad=5)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(3):
        for j in range(3):
            p = mat[i, j] / mat[i].sum()
            color = (MINT if i == j else RUST) if p > 0.5 else (PALE if i == j else "#f2f4f5")
            txt = "white" if p > 0.5 else INK
            ax.add_patch(Rectangle((j - 0.48, 2 - i - 0.477), 0.96, 0.954, fc=color, ec="none"))
            ax.text(
                j,
                2 - i + 0.095,
                f"{mat[i, j]:,}",
                color=txt,
                ha="center",
                va="center",
                fontsize=9.2,
                weight="bold",
            )
            ax.text(
                j,
                2 - i - 0.19,
                f"{p * 100:.2f}%",
                color=txt,
                ha="center",
                va="center",
                fontsize=7.6,
            )
    ax.set_xlabel("Reader’s verdict", fontsize=8.3, labelpad=6)
    ax.set_title("Warranted vs. reported", loc="left", fontsize=10, weight="bold", pad=12)
    clean(cal)
    cal.set_title("Confidence vs. accuracy", loc="left", fontsize=10, weight="bold", pad=12)
    cal.set_ylim(0, 1.03)
    cal.set_xlim(0.31, 1.03)
    cal.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    cal.set_xticks([0.4, 0.6, 0.8, 1], ["40", "60", "80", "100"])
    cal.set_ylabel("Correct verdicts (%)", fontsize=8.2)
    cal.set_xlabel("Mean top probability (%)", fontsize=8.3, labelpad=6)
    cal.grid(axis="y", color=LINE, linewidth=0.6)
    cal.plot([0.3, 1], [0.3, 1], lw=0.9, ls="--", c=MUTED, zorder=0)
    for temp, title, marker, color in [("raw", "Raw", "o", BLUE), ("fitted", "Scaled", "s", RUST)]:
        bins = [
            r
            for r in read("bins")
            if (r["cohort"], r["panel"], r["budget"], r["temperature"])
            == ("optics", "study", "avg", temp)
            and int(r["n"]) > 0
        ]
        xx, yy, nn = [
            np.asarray([float(r[k]) for r in bins]) for k in ("confidence", "accuracy", "n")
        ]
        cal.plot(
            xx, yy, color=color, linewidth=1.1, marker=marker, markersize=3.7, label=title, zorder=3
        )
        cal.scatter(
            xx,
            yy,
            s=10 + 55 * np.sqrt(nn / nn.sum()),
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
        )
    cal.legend(loc="upper left", frameon=False, fontsize=7.8, handlelength=1.2, handletextpad=0.5)
    save(fig, "reporting")


def planning():
    """Show the cost of having to execute the rest of the policy as well."""
    prepare()
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 4.18))
    fig.subplots_adjust(left=0.251, right=0.979, bottom=0.15, top=0.823, wspace=0.15)
    symbols = [
        ("margins", "margin", MINT, "o", "Opening with optimal continuation"),
        ("realized", "gain", RUST, "D", "Entire deployed tree"),
    ]
    for i, (ax, (co, budget)) in enumerate(zip(axes, STRESS, strict=True)):
        clean(ax)
        ax.set_xlim(-7.43, 4.93)
        ax.set_xticks([-6, -4, -2, 0, 2, 4])
        ax.set_ylim(-0.6, len(PLANS) - 0.3)
        ax.set_title(
            ["Circuits · 3 tests", "Diffraction · 4 tests"][i],
            loc="left",
            fontsize=10,
            weight="bold",
            pad=12,
        )
        ax.set_yticks([])
        for a in (1.5, 5.5, 7.5):
            ax.axhline(a, color=LINE, lw=0.58)
        ax.grid(axis="x", color=LINE, lw=0.5, ls=":")
        ax.axvline(0, color=INK, lw=0.85)
        optimal = get("pairs", cohort=co, budget=budget, policy="oracle")
        ax.axvline(100 * float(optimal["margin"]), color=BLUE, lw=1, ls="--")
        for j, (policy, title) in enumerate(PLANS):
            y = len(PLANS) - 1 - j
            if i == 0:
                ax.text(
                    -0.055,
                    y,
                    title,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=8.4,
                    weight="bold" if policy == "step_hybrid" else "normal",
                )
            for k, (source, key, shade, marker, label) in enumerate(symbols):
                d = get(source, "lookahead/tables", cohort=co, budget=budget, policy=policy)
                mid, low, high = [100 * float(d[key]) for key in (key, "lo", "hi")]
                if low < ax.get_xlim()[0] or high > ax.get_xlim()[1]:
                    raise ValueError((co, policy, source, low, high))
                off = y + (0.138 if k == 0 else -0.138)
                ax.plot([low, high], [off, off], color=shade, lw=1.6, solid_capstyle="round")
                ax.plot(
                    mid,
                    off,
                    marker=marker,
                    ms=4.65,
                    mfc=shade,
                    mec="white",
                    mew=0.45,
                    ls="none",
                    label=label if not (i or j) else None,
                )
    from matplotlib.lines import Line2D

    keys = [
        Line2D([], [], color=c, marker=m, markersize=4.5, label=label)
        for _, _, c, m, label in symbols
    ]
    keys.append(Line2D([], [], color=BLUE, linestyle="--", linewidth=1, label="Oracle"))
    fig.legend(
        handles=keys,
        loc="upper center",
        bbox_to_anchor=(0.516, 1.005),
        columnspacing=1.78,
        handletextpad=0.55,
        ncols=3,
        frameon=False,
        fontsize=8.5,
    )
    fig.text(
        0.611,
        0.028,
        "Gain over the best common first test (percentage points)",
        ha="center",
        fontsize=8.45,
        color=MUTED,
    )
    save(fig, "planning")


def main():
    from .menu_figure import menus

    from .case_figure import cases

    from .deadline_figure import deadline
    from .credit_figure import credit
    from .start_figure import starts
    from .handoff_figure import handoff
    from .density_figure import density
    from .confirmation_figure import confirmation
    from .disclosure_figure import disclosure
    from .acquisition_figure import acquisition

    plots = (starts, menus, cases, deadline, transfer, planning, reports,
             credit, handoff, density, confirmation, disclosure, acquisition)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", help="figure names, all if omitted")
    wanted = parser.parse_args().figures
    if not set(wanted).issubset({f.__name__ for f in plots}):
        parser.error("unknown plot name")
    for plot in plots:
        if not wanted or plot.__name__ in wanted:
            plot()
            print(plot.__name__, "rendered")


if __name__ == "__main__":
    main()
