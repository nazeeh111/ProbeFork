"""Draw the three prespecified comparisons, including the budget crossover."""

from __future__ import annotations

from .menu_figure import INK, LINE, MINT, MUTED, RUST, plt, prepare, save
from .tabulate import get, read

FOLDER = "handoff/tables"
SPECS = (
    ("ELX", "EEX", "avg", "Learned middle vs entropy", "Same opening and exact last test"),
    ("ELX", "LLL", "avg", "Hybrid vs learned throughout", "Replace the opening and last test"),
    ("ELD", "EED", "4", "Learned second test vs entropy", "Same opening and exact last two"),
)


def signed(value):
    return f"{100 * float(value):+.2f}".replace("-", "−")


def handoff():
    prepare()
    fig = plt.figure(figsize=(7.5, 2.62))
    ax = fig.add_axes((0.395, 0.177, 0.398, 0.70))
    transform = ax.get_yaxis_transform()
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
    ax.tick_params(axis="both", length=0, pad=4, labelsize=8)
    ax.set_xlim(-2.7, 3.45)
    ax.set_xticks(range(-2, 4))
    ax.set_ylim(-0.53, 2.53)
    ax.set_yticks([])
    ax.grid(axis="x", color=LINE, linewidth=0.45)
    ax.axvline(0, color=INK, linewidth=0.85)
    for y in (0.5, 1.5):
        ax.plot([-1, 1.5], [y, y], color=LINE, lw=0.55, transform=transform, clip_on=False)
    for x, label, align in [
        (-0.98, "Change in policy", "left"),
        (0.50, "Planned comparison", "center"),
        (1.155, "3 tests", "center"),
        (1.407, "4 tests", "center"),
    ]:
        ax.text(
            x, 2.68, label, transform=transform, fontsize=8.3, weight="bold", ha=align, color=MUTED
        )
    for i, (a, b, budget, title, detail) in enumerate(SPECS):
        keys = dict(cohort="aperture", method=a, control=b)
        row = get("contrasts", FOLDER, **keys, budget=budget)
        assert row["planned"] == "1"
        y = 2 - i
        ax.text(-0.98, y + 0.10, title, transform=transform, weight="bold", fontsize=8.55)
        ax.text(-0.98, y - 0.19, detail, transform=transform, color=MUTED, fontsize=7.65)
        mu, lo, hi = (100 * float(row[k]) for k in ("difference", "low", "high"))
        seeds = sorted(
            100 * float(v["difference"])
            for v in read("differences", FOLDER)
            if v["planned"] == "1" and v["method"] == a and v["control"] == b
        )
        assert len(seeds) == 12 and abs(sum(seeds) / 12 - mu) < 1e-12
        # Place all seeds on the same scale. Close estimates share no lane.
        lanes = []
        for value in seeds:
            k = next(
                (j for j, previous in enumerate(lanes) if value - previous > 0.135), len(lanes)
            )
            if k == len(lanes):
                lanes.append(value)
            lanes[k] = value
            ax.plot(
                value,
                y + 0.215 + k * 0.067,
                marker="o",
                markersize=2.5,
                color=MUTED,
                markeredgewidth=0,
                zorder=3,
            )
        ax.plot([lo, hi], [y + 0.03, y + 0.03], color=MINT, linewidth=2.5, solid_capstyle="round")
        ax.plot(
            mu,
            y + 0.03,
            marker="D",
            markersize=5.7,
            color=MINT,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )
        text = f"{mu:+.2f}  [{lo:.2f}, {hi:.2f}]".replace("-", "−")
        ax.text(
            0.5,
            y - 0.293,
            text,
            fontsize=8.15,
            transform=transform,
            ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
        )
        for tests, x in [(3, 1.155), (4, 1.407)]:
            result = get("contrasts", FOLDER, **keys, budget=tests)
            value = float(result["difference"])
            color = RUST if value < 0 else INK
            ax.text(
                x,
                y,
                signed(value) if value else "0.00",
                ha="center",
                va="center",
                fontsize=8.9,
                color=color,
                transform=transform,
            )
    fig.text(
        0.5,
        0.01,
        "Change in certified diagnoses (percentage points)  •  512 new aperture systems",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=MUTED,
    )
    save(fig, "handoff")
