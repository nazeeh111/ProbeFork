"""Post-analysis check of Mean and Eligible training identity and deployment support."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from tools.bindingreplay.population import load

from . import CHUNKS, ROOT, SEEDS, digest, require
from .compare import identity
from .registry import inventory
from .run import encode, hash_arrays


def support():
    """Check the entire size-16 training population, including undrawn menus."""
    panels = [p for p in load(5) if p.n == 16]
    minima = Counter()
    for pair in panels:
        for words in pair.words:
            for j, k in combinations(range(5), 2):
                counts = Counter((x >> j & 1, x >> k & 1) for x in words)
                require(len(counts) == 4, "ineligible training follow-up")
                minima[min(counts.values())] += 1
    require(sum(minima.values()) == 31200, "training grid count")
    return {
        "pairs": len(panels),
        "weight": sum(p.weight for p in panels),
        "arms": 2 * len(panels),
        "unordered_grids": sum(minima.values()),
        "smallest_cell": {str(k): v for k, v in sorted(minima.items())},
    }


def same_files(folder):
    result = {}
    for seed in SEEDS:
        hashes = {}
        for kind in ("training", "fit"):
            a, b = (folder / f"{kind}/{mode}-{seed}.npz" for mode in ("mean", "eligible"))
            require(a.read_bytes() == b.read_bytes(), "differing archives", seed, kind)
            hashes[kind] = digest(a)
        result[str(seed)] = hashes
    return result


def opportunities(bits):
    """A test is useful on a particular branch iff both cells have positive size."""
    d, n, m = bits.shape
    small = np.full(d, n)
    for j, k in combinations(range(m), 2):
        code = bits[:, :, j] + 2 * bits[:, :, k]
        for value in range(4):
            small = np.minimum(small, (code == value).sum(axis=1))
    return small == 0


def inspect(folder, key, header):
    with np.load(folder / f"deploy/{key}.npz", allow_pickle=False) as z:
        observed = {field: z[field] for field in ("first", "fmax", "smax", "emax")}
        require(
            hash_arrays(observed, "first", "fmax", "smax", "emax")
            == header["chunks"][key]["scores_sha256"],
            "different scores",
            key,
        )
        names = z["names"].tolist()
        gap = opportunities(z["bits"])
    indices = [[names.index(f"{m}:{s}:{m}") for s in SEEDS] for m in ("mean", "eligible")]
    a, b = indices
    for stage in ("smax", "emax"):
        require(
            np.array_equal(observed[stage][a], observed[stage][b]),
            "later decisions differ",
            key,
            stage,
        )
    masks = observed["fmax"][a] != observed["fmax"][b]
    scored = (observed["first"][a] != observed["first"][b]).any(axis=2)
    require(not (masks & ~scored).any(), "changed choice at equal scores", key)
    require(not scored[:, ~gap].any(), "different openings on a complete grid", key)
    return {
        "arms": len(gap),
        "arms_missing_a_cell": int(gap.sum()),
        "arms_with_any_distinct_maximizer_set": int(masks.any(axis=0).sum()),
        "seed_arms": int(masks.size),
        "seed_arms_with_distinct_maximizer_sets": int(masks.sum()),
        "seed_arms_with_distinct_scores": int(scored.sum()),
    }


def confirm(folder):
    _, design, weights = inventory(folder, pilot=False)
    reference = Path(__file__).with_name("evidence.json")
    header = json.loads(reference.read_bytes())["summary"]
    require(header["design"] == design and header["weights"] == weights, "different fitted state")
    identity(folder, header)
    data = support()
    identical = same_files(folder)
    totals = defaultdict(Counter)
    for k in CHUNKS:
        totals[k.split("-")[0]].update(inspect(folder, k, header))
    return {
        "training_support": data,
        "identical_archives": identical,
        "deployment": {k: dict(v) for k, v in totals.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results/pooling")
    parser.add_argument("--print", dest="emit", action="store_true")
    args = parser.parse_args()
    raw = encode(confirm(args.folder))
    if args.emit:
        print(raw.decode(), end="")
    else:
        require(
            Path(__file__).with_name("equivalence.json").read_bytes() == raw,
            "training identity receipt",
        )
        print("All 31,200 training grids and 24 pairs of fit and training archives agree.")
