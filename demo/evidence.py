"""Check the first prespecified aperture, all detector histories and all budgets."""

from __future__ import annotations

import argparse
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import re
import subprocess

from probefork import Placement, UnknownEpisode, UnknownOracle
from probefork.domains.optics import intensity

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"results"/"placement"/"data"/"aperture.jsonl.gz"


def example():
    with gzip.open(DATA, "rt") as stream:
        row = json.loads(next(stream))
    if row["id"] != "aperture-00000":
        raise ValueError("changed example selection")
    pair = Placement.from_dict(row["placement"])
    if [list(q) for q in pair.check()] != row["forced"]:
        raise ValueError("inconsistent opening counts")
    return pair


def instrument(pair):
    data = pair.as_dict()
    base = data["base"]
    if base["apparatus"] != {"period": 4, "radius": 2}:
        raise ValueError("unexpected geometry")
    return dict(slot=data["slot"], sites=[h["sites"] for h in base["hypotheses"]],
                shared=list(zip(base["probes"], base["invert"], strict=True)),
                x=data["arms"]["left"], y=data["arms"]["right"], z=data["alternative"])


def paths(panels):
    tables = tuple(p.compile() for p in panels)
    oracles = [UnknownOracle(tables, target=k) for k in ("specimen", "assisted", "joint")]
    group = oracles[0].table
    rows = []
    for depth in range(4):
        for chosen in combinations(range(7), depth):
            for bits in product(range(2), repeat=depth):
                history = tuple(zip(chosen, bits, strict=True))
                live = group.full
                for j, bit in history:
                    c = group.columns[j]
                    live &= c if bit else ~c
                if not live:
                    continue
                truth = (live & -live).bit_length()-1
                run = UnknownEpisode(tables, *divmod(truth, 16), 3, target="specimen")
                state = run.observe()
                for j in chosen:
                    state = run.measure(j)
                proof = state.prove()
                score = run.submit(proof)
                assert state.history == history and state.live == live and score.valid
                prices = []
                for o in oracles:
                    v = o.value(3-depth, live)
                    prices.append([v.solved, -v.neg_cost, o.choose(3-depth, live)])
                rows.append(dict(history=history, live=proof.candidates, names=state.specimens(),
                                 report=proof.verdict, separator=proof.separator,
                                 public=score.reward, values=prices))
    return dict(cells=rows, openings=[[[v.solved, -v.neg_cost] for v in o.q(3)] for o in oracles])


def reference(pair):
    panels = (*pair.arrangements()[0], pair.alternate)
    powers, answers = [], []
    for panel in panels:
        cfg = panel.as_dict()
        powers.append([[intensity(cfg["apparatus"], h, p) for p in cfg["probes"]]
                       for h in cfg["hypotheses"]])
        answers.append([[panel.read(i, j) for j in range(7)] for i in range(16)])
    return dict(config=instrument(pair), power=powers, bits=answers,
                devices=[paths(ps) for ps in pair.arrangements()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    pair = example()
    if args.refresh:
        html = HERE/"evidence.html"
        data = json.dumps(instrument(pair), separators=(",", ":"), sort_keys=True)
        needle = r'(<script type="application/json" id="fixture">)(.*?)(</script>)'
        new, count = re.subn(needle, lambda m: m[1]+data+m[3], html.read_text())
        if count != 1:
            raise ValueError("fixture script")
        html.write_text(new)
    subprocess.run(["node", str(HERE/"evidence.mjs")], check=True,
                   text=True, input=json.dumps(reference(pair)))


if __name__ == "__main__":
    main()
