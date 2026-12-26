"""Check the entire fixed-score construction or export one physical instance."""

import argparse
import json
from pathlib import Path

from probefork import UnknownEpisode, UnknownOracle
from . import HEADS, instrument, library, tables
from .bounds import B, certify, constants, require


def play(pair, head, budget):
    root = UnknownEpisode(pair, 0, 0, budget, target="specimen").observe()
    policy = head.planner(root)
    successes = 0
    charges = 0
    for index in range(root.table.n):
        trial = UnknownEpisode(pair, *divmod(index, root.names), budget, target="specimen")
        obs = trial.observe()
        while (j := policy.choose(obs.remaining, obs.live)) is not None:
            obs = trial.measure(j)
        score = trial.submit(obs.prove())
        require(score.valid, "invalid public evidence")
        charges += score.spent
        successes += score.reward
    return dict(wins=successes, purchases=charges)


def check():
    record = dict(bounds=constants(), sizes=[], devices=[])
    for h in range(4, 8):
        joint = library(h)
        pair = tables(h)
        optimum = (1 << (h-1))-4
        target = UnknownOracle(pair, target="specimen").value(h)
        require(target.solved == optimum, "oracle disagreement")
        trials = []
        for i, head in enumerate(HEADS):
            require(head.b == B[i] and head.sign.counterexample(2) is None, "head mismatch")
            played = play(pair, head, h)
            require(played["wins"] == (0 if i else optimum), "deployed result")
            trials.append(dict(early=certify(joint, h, i, True),
                               forced=certify(joint, h, i, False), replay=played))
        record["sizes"].append(dict(budget=h, names=joint.n, public=optimum,
                                    cost=-target.neg_cost, heads=trials))
    for device in ("circuit", "grating"):
        for h in (4, 5):
            linked = instrument(h, device)
            record["devices"].append(dict(device=device, budget=h,
                                          responses=2*linked.left.compile().n*(h+2)))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--print", action="store_true", help="print the complete verification record")
    mode.add_argument("--device", choices=["circuit", "grating"], help="output a simulator family")
    p.add_argument("--budget", type=int, choices=(4, 5, 6), default=4)
    args = p.parse_args()
    if args.device:
        print(json.dumps(instrument(args.budget, args.device).as_dict(), sort_keys=True))
        return
    result = check()
    if args.print:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        require(result == json.loads(Path(__file__).with_name("evidence.json").read_bytes()),
                "record differs")
        for item in result["sizes"]:
            print(item["budget"], "readings,", item["names"], "names, wins",
                  [t["replay"]["wins"] for t in item["heads"]], "optimum", item["public"])


if __name__ == "__main__":
    main()
