"""Draw analytic bounds for the first unmatched budget, using no fitted data."""

from fractions import Fraction as F

from .menu_figure import INK, LINE, MINT, MUTED, RUST, plt, prepare, save


def rates(rho):
    """Asymptotic lower and upper rate bounds for even populations."""
    if rho < 1:
        raise ValueError("the plotted population range starts at 1")
    low = min((rho - 1) / 4, (2 * rho + 3) / 18, F(2, 3))
    high = min((rho - 1) / 4, (rho + 1) / 8, F(2, 3))
    return low / rho, high / rho


def _draw(ax, left, right):
    samples = [F(i, 240) for i in range(left, right + 1)]
    x = list(map(float, samples))
    bounds = [rates(value) for value in samples]
    lo = [100 * float(pair[0]) for pair in bounds]
    hi = [100 * float(pair[1]) for pair in bounds]
    if any(a > b or b - a > F(1, 234) for a, b in bounds):
        raise ValueError("inconsistent population bounds")
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
    ax.tick_params(axis="both", length=0, pad=3.7, labelsize=8)
    ax.grid(axis="y", linewidth=0.48, color=LINE)
    ax.set_axisbelow(True)
    ax.set_xlim(x[0], x[-1])
    ax.fill_between(x, lo, hi, color="#f6ddce", linewidth=0)
    ax.plot(x, lo, lw=1.95, color=MINT, solid_capstyle="round")
    region = [i for i, u in enumerate(samples) if 3 <= u <= F(9, 2)]
    ax.plot(
        [x[i] for i in region],
        [hi[i] for i in region],
        lw=1.45,
        ls=(0, (3.2, 1.4)),
        color=RUST,
    )


def density():
    if rates(F(3)) != (F(1, 6), F(1, 6)) or rates(F(9, 2)) != (F(4, 27), F(4, 27)):
        raise ValueError("sharp rates disagree")
    prepare()
    fig = plt.figure(figsize=(7.5, 2.72))
    ax = fig.add_axes((0.061, 0.232, 0.432, 0.567))
    zoom = fig.add_axes((0.594, 0.232, 0.379, 0.567))
    for panel, label, sub in [
        (ax, "A   Maximum change in certification", "Percentage points, even populations"),
        (zoom, "B   Where the bounds separate", "Same quantity, enlarged vertical scale"),
    ]:
        panel.text(0, 1.22, label, fontsize=9.7, weight="bold", transform=panel.transAxes)
        panel.text(0, 1.081, sub, fontsize=8, color=MUTED, transform=panel.transAxes)
    _draw(ax, 240, 8 * 240)
    ax.set_ylim(-0.02, 19.0)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax.plot(3, 100 / 6, "o", ms=4.6, mfc=MINT, mec="white", mew=0.7)
    ax.text(3.41, 17.02, "Peak  1/6", color=MINT, fontsize=8.1, weight="bold")
    ax.text(5.45, 6.43, "Exact limit", color=MINT, fontsize=8.0, weight="bold")
    _draw(zoom, 3 * 240, 9 * 120)
    zoom.set_ylim(13.91, 16.98)
    zoom.set_yticks([14, 15, 16])
    zoom.set_xticks([3, 3.5, 4, 13 / 3, 4.5], labels=["3", "3.5", "4", "13/3", "4.5"])
    zoom.text(3.73, 16.29, "Upper bound", color=RUST, fontsize=8.0, weight="bold")
    zoom.text(3.23, 14.49, "Construction", color=MINT, fontsize=8.0, weight="bold")
    zoom.plot([13 / 3, 13 / 3], [100 * 35 / 234, 200 / 13], lw=1, color=INK)
    zoom.annotate(
        "0.43 pts", xy=(13/3, 15.16), xytext=(4.18, 14.47),
        ha="center", va="center", fontsize=7.8,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.68, shrinkB=0),
    )
    fig.text(
        0.52,
        0.047,
        r"Population relative to the number of $k$-reading words     $\rho = N / 2^k$",
        ha="center",
        color=MUTED,
        fontsize=8.5,
    )
    save(fig, "density")
