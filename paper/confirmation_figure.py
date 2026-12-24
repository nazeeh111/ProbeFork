"""Plot each paired seed contrast and its prespecified interval."""

from math import ceil, floor
from statistics import mean

from .menu_figure import INK, LINE, MINT, MUTED, RUST, plt, prepare, save
from .tabulate import get


def groups():
    for n, folder, control in (
        (12, "strict", "together"),
        (64, "confirmation", "together"),
        (64, "confirmation", "rotated"),
    ):
        record = get(
            "contrasts", folder + "/tables", rows="heldout", metric="success",
            a="paired", b=control,
        )
        x = [100 * float(a) for a in record["by_seed"].split()]
        if len(x) != n or not abs(mean(x) - 100 * float(record["difference"])) < 1e-10:
            raise ValueError("incorrect paired seed vector")
        if float(record["level"]) != 1 - 0.05 / (3 if n == 12 else 2):
            raise ValueError("wrong interval")
        label = "Together" if control == "together" else "Rotated"
        yield label, n, x, 100 * float(record["lo"]), 100 * float(record["hi"])


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def confirmation():
    prepare()
    data = list(groups())
    xlo = floor(min(min(row[2]) for row in data) - 0.12)
    xhi = ceil(max(max(row[2]) for row in data) + 0.12)
    fig = plt.figure(figsize=(7.5, 2.86))
    ax = fig.add_axes((0.229, 0.175, 0.442, 0.704))
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-0.51, 2.49)
    ax.set_xticks(list(range(xlo + xlo % 2, xhi + 1, 2)))
    ax.set_yticks([])
    ax.tick_params(axis="both", length=0, pad=3)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.45, color=LINE)
    ax.axvline(0, color=INK, lw=0.9)
    transform = ax.get_yaxis_transform()
    for y in (0.5, 1.5):
        ax.plot([-0.49, 1.71], [y, y], transform=transform, color=LINE, lw=0.54, clip_on=False)
    for x, text, align in [
        (-0.49, "Paired minus", "left"), (0.5, "Seed differences", "center"),
        (1.08, "Mean and interval", "left"), (1.71, "Wins", "right"),
    ]:
        ax.text(x, 2.59, text, weight="bold", transform=transform, ha=align, fontsize=8.35)
    for i, (label, n, values, lo, hi) in enumerate(data):
        y = 2 - i
        color = RUST if i == 0 else MINT
        ax.text(-0.49, y + 0.05, label, ha="left", color=INK, weight="bold",
                transform=transform, fontsize=8.45)
        sub = "Earlier · 12 seeds" if n == 12 else "Fresh · 64 seeds"
        ax.text(-0.49, y - 0.24, sub, ha="left", color=MUTED, transform=transform, fontsize=7.7)
        # Use a reproducible vertical offset to prevent overprinting nearby seeds.
        rows = []
        for val in sorted(values):
            j = next((j for j, prev in enumerate(rows) if val - prev > 0.017 * (xhi - xlo)), len(rows))
            if j == len(rows):
                rows.append(val)
            else:
                rows[j] = val
            ax.plot(val, y + 0.017 + 0.057 * j, "o", color=color, ms=2.7,
                    mec="white", mew=0.25, clip_on=False)
        ctr = mean(values)
        ax.plot([lo, hi], [y - 0.2] * 2, color=INK, lw=1.65, solid_capstyle="round")
        ax.plot(ctr, y - 0.2, marker="D", color=INK, ms=4.3, mec="white", mew=0.65)
        ax.text(1.08, y + 0.05, signed(ctr), weight="bold", color=INK, fontsize=8.7,
                transform=transform)
        ax.text(1.08, y - 0.24, f"[{signed(lo)}, {signed(hi)}]", color=MUTED, fontsize=7.85,
                transform=transform)
        ax.text(1.71, y - 0.067, f"{sum(v > 0 for v in values)}/{n}", ha="right",
                color=INK, fontsize=8.45, transform=transform)
    fig.text(0.45, 0.026, "Change in held-out certification (percentage points)",
             fontsize=8.0, color=MUTED, ha="center")
    save(fig, "confirmation")
