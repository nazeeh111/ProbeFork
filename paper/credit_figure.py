"""Show how experimental and reporting gains change together for every seed."""

from __future__ import annotations

import numpy as np

from .menu_figure import INK, LINE, MINT, MUTED, RUST, plt, prepare, save
from .tabulate import get, read

BLUE = "#275d87"
FOLDER = "incentives/tables"


def differences():
    inputs = [r for r in read("seedwise", FOLDER) if r["cohort"] == "fresh"]
    seeds = sorted({int(r["seed"]) for r in inputs})
    assert len(seeds) == 12
    out = []
    for metric in ("available", "certified"):
        row = get(
            "contrasts",
            FOLDER,
            x="priority",
            y="signed",
            cohort="fresh",
            reader="average",
            metric=metric,
        )

        def score(mode, i):
            rows = [
                r
                for r in inputs
                if int(r["seed"]) == i and r["mode"] in ("count-" + mode, "basis-" + mode)
            ]
            assert len(rows) == 2
            return sum(int(r[metric]) for r in rows) / sum(int(r["trials"]) for r in rows)

        d = np.array([score("priority", i) - score("signed", i) for i in seeds])
        assert np.allclose(d, np.fromstring(row["seed_differences"], sep=" "), rtol=0, atol=1e-14)
        summary = np.array([float(row[k]) for k in ("diff", "lo", "hi")])
        assert abs(d.mean() - summary[0]) < 1e-14 and row["primary"] == "1"
        out.append((100 * d, 100 * summary))
    return seeds, out


def credit():
    prepare()
    seeds, outcomes = differences()
    fig, ax = plt.subplots(figsize=(7.45, 2.95))
    fig.subplots_adjust(left=0.064, right=0.987, top=0.795, bottom=0.154)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK, lw=0.92)
    ax.set_ylim(-8.5, 55)
    ax.set_xlim(-0.72, 14.45)
    ax.tick_params(length=0, pad=3)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xticks([*range(12), 13.08], [*map(str, seeds), "Mean"])
    ax.axvspan(11.72, 14.45, facecolor="#edf4f5", zorder=-2)
    fig.text(0.016, 0.925, "Effect of credit for conclusive evidence", fontsize=10.4, weight="bold")
    fig.text(
        0.016, 0.85, "Change from signed credit, in percentage points", fontsize=8.35, color=MUTED
    )
    for j, (values, aggregate) in enumerate(outcomes):
        color = BLUE if j == 0 else MINT
        mu, lo, hi = aggregate
        xs = np.arange(12) + (-0.177 if not j else 0.177)
        ax.bar(
            xs,
            values,
            width=0.315,
            color=[color if x >= 0 else RUST for x in values],
            label=["Conclusive record", "Verified diagnosis"][j],
            zorder=2,
        )
        x = 12.56 + 1.04 * j
        ax.errorbar(
            x,
            mu,
            yerr=[[mu - lo], [hi - mu]],
            fmt="o",
            color=color,
            lw=1.25,
            markersize=5,
            capsize=3,
        )
        ax.text(x, hi + 5.0, f"{mu:+.1f}", color=color, ha="center", fontsize=8, weight="bold")
    bad = np.flatnonzero(outcomes[1][0] < 0)
    assert [seeds[i] for i in bad] == [239]
    x = bad[0] + 0.177
    ax.annotate(
        "−4.4",
        xy=(x, outcomes[1][0][bad[0]]),
        xytext=(x - 0.43, -5.6),
        ha="right",
        color=RUST,
        weight="bold",
        fontsize=8.3,
    )
    fig.text(0.487, 0.014, "Training seed", fontsize=8.2, color=MUTED, ha="center")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.34),
        ncols=1,
        fontsize=8.4,
        labelspacing=0.45,
        handlelength=1.15,
        frameon=False,
    )
    save(fig, "credit")
