"""Validate ordinary-only outcomes on 16 names and check focal intervals directly."""

from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from tools.unknownreplay import COHORTS, require
from .replay import SOURCE

ROOT = Path(__file__).parent / "records"


def trace(data, table):
    """Partition a single copy of the names. No hidden-setting logic is used."""
    moves = data["moves"][1]
    k, n, _ = moves.shape
    wins = np.zeros((k, n, 16), bool)
    cost = np.zeros_like(wins, np.int16)
    row = np.arange(n)
    names = 1 << np.arange(16)

    def visit(node, d, live):
        j = moves[:, :, node] if d < 3 else np.full_like(live, -1)
        stop = j < 0
        end = np.where(stop, live, 0)[..., None]
        wins[:] |= end == names
        cost[:] += np.where((end & names) > 0, d, 0).astype(np.int16)
        if d == 3:
            return
        col = table[row, 0, j]
        require((stop | (col == table[row, 1, j])).all(), "setting-dependent purchase")
        high = np.where(stop, 0, live & col)
        low = np.where(stop, 0, live ^ high)
        require(np.array_equal((high > 0) & (low > 0), ~stop), "invalid split")
        visit(2 * node + 1, d + 1, low)
        visit(2 * node + 2, d + 1, high)

    visit(0, 0, np.full((k, n), 65535, np.int64))
    for label, expected in (("specimen", wins), ("spent", cost)):
        require(
            np.array_equal(data[label][1], np.tile(expected, (1, 1, 2))), "path mismatch", label
        )
    return 2 * wins.size


def intervals(data):
    rows = json.loads((ROOT / "summary.json").read_bytes())["cohorts"]["aperture"]["descriptive_95"]

    def score(name, i):
        ix = [
            k for k, tag in enumerate(data["roster"]) if tag == name or tag.startswith(name + "-")
        ]
        return data["specimen"][i, ix].sum(axis=-1, dtype=np.int16)

    a, b, x, y = [score(name, i) for i in (0, 1) for name in ("specimen", "masked")]
    rng = np.random.default_rng(250152)
    seeds = rng.integers(0, 24, (20000, 24))
    systems = rng.integers(0, 320, (20000, 320))
    for tag, delta in (
        ("ordinary_gap", x - y),
        ("gap_reduction", a - b - x + y),
        ("masked_change", y - b),
        ("specimen_minus_ordinary_replan", a - score("replan", 1)),
    ):
        values = np.empty(len(seeds))
        for start in range(0, len(values), 100):
            t = slice(start, start + 100)
            values[t] = delta[seeds[t, :, None], systems[t, None, :]].mean((1, 2)) / 32
        expected = [float(Fraction(rows[tag][end])) for end in ("low", "high")]
        require(
            np.allclose(expected, np.quantile(values, [0.025, 0.975]), rtol=0, atol=1e-15),
            "interval",
            tag,
        )


if __name__ == "__main__":
    count = 0
    for key in COHORTS:
        with (
            np.load(ROOT / f"{key}.npz", allow_pickle=False) as z,
            np.load(SOURCE / f"deployment/{key}.npz", allow_pickle=False) as archive,
        ):
            raw = dict(z.items())
            require(np.array_equal(raw["ids"], archive["ids"]), "system labels")
            count += trace(raw, archive["columns"])
            if key == "aperture":
                intervals(raw)
    print(f"{count:,} restricted outcomes and four crossed intervals verified independently.")
