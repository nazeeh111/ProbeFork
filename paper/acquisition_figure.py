"""Locate the loss after transfer and compare the pooling effect on new panels."""

from .menu_figure import prepare, save, plt, INK, MINT, RUST, MUTED, LINE
from .tabulate import get

BLUE = "#255D87"


def acquisition():
    prepare()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.48, 2.96),
                                    gridspec_kw={"width_ratios": (1.07, 1.)})
    fig.subplots_adjust(left=.103, right=.935, bottom=.188, top=.785, wspace=.55)
    for ax in (left, right):
        for name, s in ax.spines.items():
            s.set_visible(name == "bottom")
        ax.tick_params(length=0, pad=4, labelsize=8)
        ax.grid(axis="x", lw=.55, color=LINE)
        ax.set_axisbelow(True)
    left.set_title("What is lost after the first test?", loc="left",
                   fontsize=9.3, weight="bold", pad=24)
    data = "binding/tables"
    def policy(name):
        return get("policies", data, population="named", mode=name, native=True)

    rules = ("initial", "total", "marginal", "sampled", "partner", "joint", "rollout")
    left.set(xlim=(3.5, 11.1), ylim=(6.6, -.55), xticks=(4, 6, 8, 10))
    left.set_yticks(range(len(rules)), [r.capitalize() for r in rules])
    shared = 100*float(policy("shared")["success"])
    left.axvline(shared, color=RUST, ls=(0, (3, 2)), lw=1.15, zorder=0)
    for i, method in enumerate(rules):
        entry = policy(method)
        first, earned = (100*float(entry[k]) for k in ("opening", "success"))
        left.hlines(i, earned, first, color=BLUE, lw=1.2)
        left.scatter(first, i, s=40, facecolor="white", edgecolor=BLUE, lw=1.25, zorder=3)
        left.scatter(earned, i, s=13, facecolor=MINT, edgecolor="white", lw=.35, zorder=4)
    for u, title, color, face in ((0., "Earned", MINT, MINT), (.301, "Best finish", BLUE, "white")):
        left.scatter(u+.015, 1.08, transform=left.transAxes, s=19, facecolor=face,
                     edgecolor=color, lw=1, clip_on=False)
        left.text(u+.055, 1.08, title, transform=left.transAxes, va="center", fontsize=7.6,
                  color=MUTED)
    left.plot([.711, .764], [1.08]*2, transform=left.transAxes, ls="--", lw=1.1,
              color=RUST, clip_on=False)
    left.text(.79, 1.08, "Shared", transform=left.transAxes, va="center",
              color=RUST, fontsize=7.6)
    left.set_xlabel("Six tests, certified (%)", fontsize=8.1, labelpad=5)

    right.set_title("Does max pooling help?", loc="left", fontsize=9.3, weight="bold", pad=24)
    right.text(0, 1.08, "Seven tests, Max minus Mean", transform=right.transAxes,
               fontsize=7.8, color=MUTED, va="center")
    right.set(xlim=(-1.15, 1.43), ylim=(4.0, -.57), xticks=(-1, -.5, 0, .5, 1))
    right.axvline(0, color=INK, lw=.9)
    right.axhline(.76, color=LINE, lw=.7)
    heights = [0, 1.43, 2.4, 3.37]
    right.set_yticks(heights, ["Selected pairs", "New circuits", "New masks", "Combined"])
    for i, tag in zip(heights, ("paired", "circuit", "optics", "single"), strict=True):
        datum = get("contrasts" if not i else "crossed", "pooling/tables",
                    population=tag, a="max", b="mean")
        delta, lo, hi = (100*float(datum[v]) for v in ("mean", "lo", "hi"))
        color = MINT if not i else BLUE
        right.hlines(i, lo, hi, color=color, lw=1.35)
        right.vlines([lo, hi], i-.084, i+.084, lw=1.05, color=color)
        right.scatter(delta, i, color=color, s=34, marker="D" if not i else "o",
                      edgecolor="white", lw=.75, zorder=4)
        right.text(1.035, i, f"{delta:+.2f}".replace("-", "−"), fontsize=7.8,
                   va="center", color=INK, transform=right.get_yaxis_transform())
    right.set_xlabel("Change in certification (points)", fontsize=8.1, labelpad=5)
    save(fig, "acquisition")
