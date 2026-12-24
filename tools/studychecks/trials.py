"""Separate case-frequency weights, terminal leaves, and resampling units."""

from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def systems():
    counts = {}
    for name in ("optics", "matched", "unconditioned"):
        with gzip.open(RESULTS / "datasets" / f"{name}.jsonl.gz", "rt") as f:
            rows = list(map(json.loads, f))
        instruments = set()
        cases = set()
        for entry in rows:
            panel = entry["family"]["base"] if "family" in entry else entry["panel"]
            apparatus = json.dumps(panel["apparatus"], sort_keys=True)
            library = sorted(json.dumps(h, sort_keys=True) for h in panel["hypotheses"])
            instruments.add(apparatus)
            cases.add((apparatus, tuple(library)))
        require(len(cases) == len(rows), "repeated instrument and candidate library")
        counts[name] = dict(systems=len(cases), apparatuses=len(instruments))
    require(counts["optics"] == dict(systems=320, apparatuses=1), "primary units")
    return counts


def leaves():
    hist, wins, purchased = Counter(), 0, 0
    seeds = json.loads((ROOT / "experiments/run.json").read_text())["seeds"]
    for b in (3, 4):
        for arm in ("left", "right"):
            with np.load(RESULTS / "paths" / f"optics-{b}-{arm}.npz", allow_pickle=False) as d:
                chosen = [d["names"].tolist().index(f"smol:{s}") for s in seeds]
                cell = d["cell"]
                live = d["live"][chosen]
                correct = live == cell
                wins += int(correct.sum())
                purchased += int((d["traces"][chosen] >= 0).sum())
                for s in range(len(seeds)):
                    for i in range(len(cell)):
                        counts = Counter(int(v) for v in live[s, i, correct[s, i]])
                        for mask, times in counts.items():
                            require(times == mask.bit_count(), "incomplete leaf")
                            hist[times] += 1
    identified = hist.pop(1)
    ambiguous = sum(k * v for k, v in hist.items())
    require(identified + ambiguous == wins == 173070, "success count")
    require(sum(hist.values()) == 34152 and ambiguous == 74177, "ambiguity leaves")
    return dict(successful_trials=wins, identification_trials=identified,
                ambiguity_trials=ambiguous, ambiguous_leaves=sum(hist.values()),
                leaf_sizes=dict(sorted(hist.items())), purchases=purchased)


if __name__ == "__main__":
    print(json.dumps(dict(units=systems(), paired=leaves()), indent=2))
