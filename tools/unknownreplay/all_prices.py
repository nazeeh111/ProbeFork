"""Extend the existing attainable-tuple test to every public system."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import COHORTS, ROOT, pin
from .checks import attainable
from .grid import bits
from .inputs import systems


def verify(folder):
    pin()
    for name in COHORTS:
        _, columns = systems(name)
        words = bits(columns)[1].tolist()
        with np.load(folder / f"reference/{name}.npz", allow_pickle=False) as z:
            fields = dict(z.items())
        count = sum(
            attainable(w, {k: int(v[i]) for k, v in fields.items()}) for i, w in enumerate(words)
        )
        print(name, len(words), "systems,", count, "distinct score and cost tuples", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/unknown")
    verify(p.parse_args().folder)
