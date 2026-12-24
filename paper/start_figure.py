"""The different-starts pair. Draw only branches ending in a certified diagnosis."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from probefork import Oracle
from probefork.realize import construction, realize

from .menu_figure import INK, LINE, MINT, MUTED, RUST, Circle, Rectangle, plt, prepare, save

# (unique mask, three ordered purchases). The instrument determines the edge labels.
PATHS = (
    ((0, (4, 1, 5)), (14, (4, 6, 3)), (36, (4, 6, 5))),
    ((0, (6, 5, 1)), (36, (6, 5, 4)), (14, (6, 3, 4)), (29, (6, 3, 1))),
)


def verify():
    family = realize(construction("different-starts"))
    arms = [family.left, family.right]
    rows = [p.compile().rows() for p in arms]
    masks = [p.as_dict()["hypotheses"] for p in arms]
    assert masks[0] == masks[1]
    for d in range(8):
        for subset in combinations(range(7), d):
            projected = [[tuple(r[j] for j in subset) for r in side] for side in rows]
            a, b = map(Counter, projected)
            assert d > 2 or a == b
            assert sorted(a.values()) == sorted(b.values())
            names = [
                [i for i, word in enumerate(data) if freq[word] == 1]
                for freq, data in zip((a, b), projected, strict=True)
            ]
            assert names[0] == names[1]
            assert d > 3 or len(names[0]) <= 1
    vectors = []
    for panel, paths in zip(arms, PATHS, strict=True):
        t = panel.compile()
        planner = Oracle(t)
        vector = [v.solved for v in planner.q(3)]
        assert planner.fixed(3)[0] == 1 and max(vector) == len(paths)
        assert vector.count(len(paths)) == 1 and vector.index(len(paths)) == paths[0][1][0]
        vectors.append(vector)
        policy = {}
        for i, ordered in paths:
            history = ()
            for j in ordered:
                assert policy.setdefault(history, j) == j
                history += ((j, t.read(i, j)),)
            assert t.survivors(history) == 1 << i
    return rows, masks[0], vectors


def starts():
    rows, masks, q = verify()
    prepare()
    w, h = 526, 278
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")

    def text(x, y, s, size=8.6, color=INK, bold=False, align="center"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=align,
            va="center",
            zorder=5,
        )

    def line(x, y, u, v, color=LINE, lw=0.75):
        ax.plot([x, u], [y, v], color=color, linewidth=lw, zorder=1)

    def draw_edge(x1, y1, x2, y2, bit):
        line(x1, y1, x2, y2, "#8aa0a7", 1.12)
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2
        ax.add_patch(Circle((x, y), 5.8, fc="white", ec="none", zorder=2))
        text(x, y, str(bit), 8.2, MUTED, True)

    def draw_test(x, y, j):
        ax.add_patch(Circle((x, y), 10, fc=RUST if j == 6 else INK, ec="white", lw=0.5, zorder=3))
        text(x, y, str(j), 9.6, "white", True)

    def aperture(x, y, i):
        ax.add_patch(Rectangle((x - 13, y - 13), 26, 26, fc="white", ec="white", zorder=3))
        holes = {(u, v) for u, v, _ in masks[i]["sites"]}
        for u, v in [(u, v) for u in range(-2, 3) for v in range(-2, 3)]:
            ax.add_patch(
                Rectangle(
                    (x + 4.25 * u - 1.78, y - 4.25 * v - 1.78),
                    3.56,
                    3.56,
                    fc=MINT if (u, v) in holes else "#dde6e6",
                    ec="none",
                    zorder=4,
                )
            )
        text(x, y + 22, f"Mask {i}", 8.3, MINT, True)

    line(263, 3, 263, 191)
    for arm, center in enumerate([128, 398]):
        paths = PATHS[arm]
        text(center - 122, 10, ["Instrument A", "Instrument B"][arm], 11.3, INK, True, "left")
        text(center + 122, 10, f"{len(paths)} of 38", 10.3, MINT, True, "right")
        line(center - 122, 23, center + 122, 23)
        coordinates = (
            [[0, -55, -55, -55], [0, 55, 26, 26], [0, 55, 84, 84]]
            if not arm
            else [[0, -56, -85, -85], [0, -56, -27, -27], [0, 56, 27, 27], [0, 56, 85, 85]]
        )
        levels = [42, 82, 122, 165]
        drawn = set()
        for (i, ordered), route in zip(paths, coordinates, strict=True):
            for k, j in enumerate(ordered):
                start = center + route[k], levels[k]
                dest = center + route[k + 1], levels[k + 1]
                if start not in drawn:
                    draw_test(*start, j)
                    drawn.add(start)
                if (start, dest) not in drawn:
                    draw_edge(*start, *dest, rows[arm][i][j])
                    drawn.add((start, dest))
            aperture(center + route[-1], levels[-1], i)

    line(6, 201, 520, 201)
    text(6, 218, "First test", 9.4, INK, True, "left")
    text(6, 241, "Best count on A", 9, INK, False, "left")
    text(6, 263, "Best count on B", 9, INK, False, "left")
    for j, x in enumerate(range(156, 517, 56)):
        text(x, 218, str(j), 9.4, RUST if j == 6 else INK, True)
        for arm, y in enumerate((241, 263)):
            best = q[arm][j] == max(q[arm])
            if best:
                ax.add_patch(Rectangle((x - 20, y - 9), 40, 18, fc="#d8f1e9", ec="none"))
            text(x, y, str(q[arm][j]), 10, MINT if best else MUTED, best)
    line(6, 229, 520, 229, LINE, 0.5)
    save(fig, "starts")


if __name__ == "__main__":
    starts()
