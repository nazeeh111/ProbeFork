"""Replay two post hoc reversals under the actual packaged measurement policy."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess

from probefork import CanonicalPlanner, Placement, UnknownEpisode, Utility
from .evidence import DATA, HERE, instrument


def devices():
    pairs = {}
    with gzip.open(DATA, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in ("aperture-00298", "aperture-00020"):
                pair = Placement.from_dict(row["placement"])
                if [list(q) for q in pair.check()] != row["forced"]:
                    raise ValueError("inconsistent opening counts")
                pairs[row["id"]] = pair
    return [pairs[key] for key in ("aperture-00298", "aperture-00020")]


def fixture(pairs, u):
    sign = u.sign
    return dict(weights=[u.a, u.b, u.c], integer=list(map(str, (sign.a, sign.b, sign.c))),
                items=list(map(instrument, pairs)))


def reference(tables, utility, d, mode):
    labels = tables*d
    full = UnknownEpisode(labels, 0, 0, 3, target="specimen").observe()
    if mode == "raw":
        planner = utility.planner(full)
    else:
        planner = CanonicalPlanner(full, utility, verified=mode == "exact")
        if planner.factor != d or planner.setting_count != 2:
            raise ValueError("wrong normalization")
    runs = []
    wins = cost = 0
    for w in range(32):
        # Plan on all 2d labels and check the original physical transcript.
        run = UnknownEpisode(tables, *divmod(w, 16), 3, target="specimen")
        obs = run.observe()
        while obs.remaining:
            survivors = full.table.survivors(obs.history)
            if survivors.bit_count() != d*obs.live.bit_count():
                raise ValueError("inconsistent survivors")
            j = planner.choose(obs.remaining, survivors)
            if j is None:
                break
            obs = run.measure(j)
        proof = obs.prove()
        score = run.submit(proof)
        if not score.valid or full.table.survivors(obs.history) != sum(
                obs.live << (32*i) for i in range(d)):
            raise ValueError("invalid projection")
        runs.append(dict(path=obs.history, live=proof.candidates, names=obs.specimens(),
                         public=score.reward, report=proof.verdict, separator=proof.separator))
        wins += score.reward
        cost += len(obs.history)
    return dict(paths=runs, wins=wins, cost=cost, first=planner.choose(3))


def replay(pair, utility):
    groups = [tuple(panel.compile() for panel in ps) for ps in pair.arrangements()]
    totals = pair.check()
    common = max(map(sum, zip(*totals, strict=True)))
    best = sum(map(max, totals))
    runs = []
    for mode in ("raw", "fixed", "exact"):
        for d in (range(1, 17) if mode == "raw" else (16,)):
            results = [reference(g, utility, d, mode) for g in groups]
            runs.append(dict(mode=mode, d=d, results=results, wins=sum(r["wins"] for r in results)))
    return dict(common=common, best=best, totals=totals, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="embed the two instruments, learned weights and shared optical engine")
    args = parser.parse_args()
    pairs, u = devices(), Utility.shipped()
    data = fixture(pairs, u)
    path = HERE/"copies.html"
    source = (HERE/"evidence.html").read_text()
    start = '<script id="engine">'
    engine = source.split(start)[1].split("</script>")[0]
    text = path.read_text()
    for tag, value in (('<script type="application/json" id="fixture">',
                        json.dumps(data, sort_keys=True, separators=(",", ":"))), (start, engine)):
        text, count = re.subn(re.escape(tag)+r".*?</script>", lambda m: tag+value+"</script>",
                              text, flags=re.S)
        if count != 1:
            raise ValueError("missing or duplicate script")
    if args.refresh:
        path.write_text(text)
    elif text != path.read_text():
        raise ValueError("stale weights, instruments or optical engine")
    oracle = dict(fixture=data, replay=[replay(pair, u) for pair in pairs])
    subprocess.run(["node", str(HERE/"copies.mjs")], check=True, text=True,
                   input=json.dumps(oracle))


if __name__ == "__main__":
    main()
