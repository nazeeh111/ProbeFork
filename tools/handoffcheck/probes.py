"""Small controls on actual apertures, with a separate scalar reference."""

import argparse
from pathlib import Path

import numpy as np

from tools import check_contexts as scalar

from . import FULL, ROOT, require
from .geometry import Menus, histories
from .panels import read, verify_scores
from .policies import NAMES, controls, play
from .population import physical, records


def reject(reason, op, *args):
    try:
        op(*args)
    except ValueError as exc:
        require(reason in str(exc), f"unexpected diagnostic {exc}")
        return
    raise AssertionError(f"missed negative control {reason}")


def small_bank(cols, budget):
    keys = set()
    frontier = {FULL}
    for h in reversed(range(1, budget + 1)):
        nxt = set()
        for s in frontier:
            for col, feature in zip(cols, scalar.features(cols, s, h), strict=True):
                if 0 < s & col < s:
                    keys.add(feature.astype("<f4").tobytes())
                    nxt.update((s & col, s & ~col))
        frontier = nxt
    return np.frombuffer(b"".join(sorted(keys)), "<f4").reshape(-1, 34)


def run(folder):
    scalar.load_numeric()
    row = next(records(folder / "data/aperture.jsonl.gz"))
    physical(row, "aperture")
    cols = tuple(row["columns"]["left"])
    menus = Menus([cols])
    slot = np.array([row["family"]["slot"]])
    for b in (3, 4):
        file = f"aperture-{b}-left.npz"
        score = read(folder / "scores" / file)
        archive = read(folder / "paths" / file)
        full, values = verify_scores(score, {})
        bank = small_bank(cols, b)
        ix = np.searchsorted(full.view("V136").ravel(), bank.view("V136").ravel())
        require(np.array_equal(full[ix], bank), "scalar split statistics")
        logits = values[:, ix]
        layers = histories(menus, b, bank)
        _, fixed = menus.fixed(b)
        q = controls(layers, fixed, slot)
        best, cost = scalar.solve(cols, b)
        require(
            np.array_equal(q["q"][0], best)
            and np.array_equal(q["cost"][0], cost)
            and q["never"][0] == scalar.solve(cols, b, int(slot[0]))[0][0],
            "scalar planning values",
        )
        case = {k: archive[k] for k in ("names", "stages")}
        case.update(
            q=q["q"],
            fixed=archive["fixed"][:1],
            live=archive["live"][:, :1],
            traces=archive["traces"][:, :1],
        )
        play(menus, layers, logits, case)
        reject("missing action vector", histories, menus, b, bank[:-1])
        reject("byte order", histories, menus, b, bank[::-1])
        case["live"][0, 0, 0] ^= 1
        reject("terminal names", play, menus, layers, logits, case)
        case["live"][0, 0, 0] ^= 1
        start = case["traces"][NAMES.index("ELX:101"), 0, :, 0]
        start[1] = -1
        reject("decision 1", play, menus, layers, logits, case)
        start[1] = start[0]
        case["stages"][NAMES.index("ELD:101"), -2] = "E"
        reject("schedule labels", play, menus, layers, logits, case)
        score["names"][[0, 1]] = score["names"][[1, 0]]
        reject("score roster", verify_scores, score, {})
    row["columns"]["left"][0] ^= 1
    reject("physical predictions", physical, row, "aperture")
    print("Both budgets matched the scalar solver. All 13 altered inputs were rejected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results/handoff")
    run(parser.parse_args().folder)
