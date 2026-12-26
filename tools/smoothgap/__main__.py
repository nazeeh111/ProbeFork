"""Verify analytical sign controls, exact intervals and executable policies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from probefork import Table, UnknownEpisode, UnknownOracle, Utility, generate
from probefork.realize import realize

from . import CIRCUIT, SMALL, masks
from .bounds import SCALE, openings, optimum


def require(ok, *why):
    if not ok:
        raise ValueError(why)


def native():
    """Regenerate the selected circuit. Only the masks below enter the independent solver."""
    f = generate(23, domain="circuit", n=16, m=6)
    f.check()
    cols = (
        *f.base.compile().columns,
        *(p.compile().columns[f.slot] for p in (f.left, f.right, f.control)),
    )
    require(f.slot == 6 and cols == CIRCUIT, "native circuit changed")
    return f


def replay(tables, h, policy):
    """Issue purchases and submit evidence on every setting and specimen."""
    leaves = {}
    count = 0
    for setting in (0, 1):
        for name in range(tables[0].n):
            episode = UnknownEpisode(tables, setting, name, h, target="specimen")
            obs = episode.observe()
            while obs.remaining:
                action = policy.choose(obs.remaining, obs.live)
                if action is None:
                    break
                obs = episode.measure(action)
            result = episode.submit(obs.prove())
            require(result.valid and not result.unjustified, "invalid public report", obs.history)
            count += result.reward
            leaves[obs.history] = obs.live.bit_count(), len(obs.specimens())
    histogram = Counter(leaves.values())
    require(
        sum(s * k for (s, n), k in histogram.items()) == 2 * tables[0].n,
        "leaf masses do not match world count",
    )
    return count, [[s, n, k] for (s, n), k in sorted(histogram.items())]


def check(n, h, cols, a, root, wins):
    """Compare the independent rational bounds with both production planners."""
    tables = tuple(Table(n, (*cols[:-3], c)) for c in cols[-3:-1])
    obs = UnknownEpisode(tables, 0, 0, h, target="specimen").observe()
    utility = Utility(float(a), 1, -2)
    require(Fraction(utility.a) == a and utility.sign.limit() is None, "sign certificate")
    smooth, threshold = utility.planner(obs), utility.sign.planner(obs)
    forced = openings(n, cols, h, a)
    best = optimum(forced)
    other = max(row.upper for j, row in enumerate(forced) if j != root)
    require(forced[root].lower > other and smooth.choose(h) == root, "unique smooth opening")
    require(best.fewest == best.most == wins, "smooth optimizer range", best)
    public = [row.public for row in forced]
    require(public[root] < max(public), "opening has no strict regret")
    oracle = UnknownOracle(tables, target="specimen")
    require(oracle.q(h) == threshold.q(h), "thresholded value or cost")
    require(public == [v.solved for v in oracle.q(h)], "independent public calculation")
    achieved, leaves = replay(tables, h, smooth)
    verified, _ = replay(tables, h, threshold)
    require((achieved, verified) == (wins, best.public), "policy execution")
    return {
        "names": n,
        "budget": h,
        "a": str(a),
        "public": public,
        "smooth": [[row.lower, row.upper] for row in forced],
        "smooth_opening": root,
        "smooth_wins": achieved,
        "smooth_leaves": leaves,
        "threshold_opening": threshold.choose(h),
        "threshold_wins": verified,
    }


def decisions():
    native()
    small = check(8, 2, SMALL, Fraction(15, 4), 3, 0)
    circuit = check(16, 3, CIRCUIT, Fraction(15, 4), 3, 10)
    require(
        small["public"] == [4, 4, 4, 2, 0] and small["smooth_leaves"] == [[4, 2, 4]],
        "eight-name example",
    )
    require(circuit["public"] == [10, 10, 10, 10, 12, 10, 7], "generated circuit")
    growing = []
    for h in range(3, 7):
        k = 1 << h
        cols = masks(h)
        require(len(cols) - 2 == 2 * h + 2, "width")
        for a in (Fraction(4), 4 - Fraction(1, 4 * k)):
            row = check(2 * k, h, cols, a, 0, 0)
            require(
                row["threshold_wins"] == 2 * k - 2 and row["public"][0] == 4,
                "incorrect transfer loss",
                h,
            )
            require(row["smooth_leaves"] == [[4, 2, k]], "pair partition", h)
            growing.append(row)
    return {"scale": SCALE, "small": small, "circuit": circuit, "growing": growing}


def devices():
    """Compile all four panels, then re-evaluate by external gate or optical simulation."""
    from tools.optical_replay import replay as field
    from tools.verilog_replay import replay_family

    cases = [("circuit", native())]
    for n, cols in ((8, SMALL), (16, masks(3)), (32, masks(4))):
        cases.extend((device, realize(Table(n, cols), device)) for device in ("circuit", "grating"))
    result = []
    for device, f in cases:
        f.check()
        panels = {key: getattr(f, key) for key in ("base", "left", "right", "control")}
        expected = {key: [list(row) for row in p.compile().rows()] for key, p in panels.items()}
        if device == "circuit":
            require(replay_family(f.as_dict()) == expected, "Icarus replay")
        else:
            require(
                {key: field(p.as_dict()) for key, p in panels.items()} == expected,
                "complex field replay",
            )
        table = f.left.compile()
        result.append(
            {
                "device": device,
                "names": table.n,
                "tests": table.m,
                "distinct_words": len(table.blocks),
                "responses": table.n * (table.m + 2),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", action="store_true", help="run independent device replays")
    parser.add_argument("--print", action="store_true", help="emit fresh JSON")
    args = parser.parse_args()
    filename, result = ("physical.json", devices()) if args.devices else ("exact.json", decisions())
    output = json.dumps(result, indent=1) + "\n"
    if args.print:
        print(output, end="")
    else:
        require(Path(__file__).with_name(filename).read_text() == output, "receipt", filename)
        print("Reproduced", filename)


if __name__ == "__main__":
    main()
