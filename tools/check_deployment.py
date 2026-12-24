"""Check the portable numerical selector on the actual offline application states."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from demo.agent import BLOCK, PAGE, panels, states
from experiments.export import export
from experiments.native import inputs
from experiments.train import restore
from probefork import Selector

ROOT=Path(__file__).resolve().parents[1]


@torch.no_grad()
def audit(checkpoint: Path):
    actor, _ = restore(checkpoint)
    released=json.loads((ROOT/"probefork/data/selector.json").read_text())
    if released!=export(checkpoint):
        raise ValueError("exported scalar model differs")
    actions=json.loads(BLOCK.search(PAGE.read_text())[2])
    details=[]
    counts=Counter()
    errors=[]
    max_coord=max_logit=0.
    for name,b,_,pair in panels():
        for arm,panel in enumerate(pair):
            t=panel.compile()
            cpu=Selector(t)
            for steps,live in states(t,b):
                x,legal=inputs(t.n,[t.columns]*len(live),steps,live)
                z=actor(torch.from_numpy(x),torch.from_numpy(legal)).numpy()
                for i,s in enumerate(live):
                    got=cpu.logits(s,steps)
                    if set(got)!=set(np.flatnonzero(legal[i])):
                        raise ValueError("legal test mismatch")
                    counts["states"]+=1
                    counts["logits"]+=len(got)
                    counts["features"]+=34*len(got)
                    for j,logit in got.items():
                        coords=np.asarray(cpu.features(s,steps,j))
                        max_coord=max(max_coord,float(np.max(np.abs(coords-x[i,j]))))
                        max_logit=max(max_logit,abs(logit-float(z[i,j])))
                    packaged=actions[name][arm][str(s*(b+1)+steps)]
                    if packaged!=z[i].argmax():
                        raise ValueError("browser and checkpoint disagree")
                    picked=cpu.choose(s,steps)
                    if packaged!=picked:
                        errors.append(dict(name=name,arm=arm,live=s,remaining=steps,
                            packaged=packaged,portable=picked,margin=got[picked]-got[packaged]))
            details.append(dict(example=name,arm=arm,states=len(actions[name][arm])))
    if max_coord>1e-6 or max_logit>1e-3 or any(r["margin"]>2*max_logit for r in errors):
        raise ValueError(f"portable inference outside tolerance: {max_coord}, {max_logit}")
    if sum(r["states"] for r in details)!=counts["states"]:
        raise ValueError("unexpected cached actions")
    return dict(**counts,feature_error=max_coord,logit_error=max_logit,choice_disagreements=errors,
                by_example=details,checkpoint=released["source"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path,nargs="?",
                   default=ROOT/"results/weights/smol-101.safetensors")
    args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.checkpoint),indent=2))


if __name__=="__main__":
    main()
