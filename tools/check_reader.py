"""Reproduce a one-query counterexample and validate the portable reader weights."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from struct import unpack

from probefork import Panel, Report, verify, prove
from probefork.reader import Witness

ROOT=Path(__file__).resolve().parents[1]


def weights(path):
    """Read only the four-scalar Float32 safetensors layout for this model."""
    data=path.read_bytes()
    size=int.from_bytes(data[:8],"little")
    header=json.loads(data[8:8+size])
    if (set(header)-{"__metadata__"}!={"weights"} or
        header["weights"]!={"dtype":"F32","shape":[4],"data_offsets":[0,16]}):
        raise ValueError("unexpected model layout")
    return list(unpack("<4f",data[8+size:]))


def example(results):
    file=results/"recordings/data/airfoil-absolute.jsonl.gz"
    with gzip.open(file,"rt") as f:
        records=[json.loads(line) for line in f]
    a,b=records[4:6]
    if a["archive_indices"]!=b["archive_indices"]:
        raise ValueError("changed airfoil group")
    data=a["panel"]
    for key in ("apparatus","hypotheses","domain"):
        if data[key]!=b["panel"][key]:
            raise ValueError("mismatched readings")
    for key in ("probes","invert"):
        data[key]=data[key]+b["panel"][key]
    panel=Panel.from_dict(data)
    if (panel.compile().m!=14 or panel.read(6,12)!=1 or
        prove(panel.compile(),((12,1),))!=Report("identified",(6,))):
        raise ValueError("diagnostic context changed")
    return [a["id"],b["id"]],panel


def model_check(root,*,refresh=False):
    results=root/"results"
    seeds=json.loads((root/"experiments/run.json").read_text())["seeds"]
    names,panel=example(results)
    hist=((12,1),)
    t=panel.compile()
    original=json.loads((results/"audit/review/width14.json").read_text())
    if original["source_menus"]!=names or list(t.columns)!=original["columns"]:
        raise ValueError("different diagnostic panel")
    all_weights=[]
    for seed in seeds:
        file=results/f"witness/reader-{seed}.safetensors"
        w=weights(file)
        cfg=json.loads(file.with_suffix(".json").read_text())
        actor=Witness(w)
        if (cfg["seed"]!=seed or cfg["certificate"]!=dict(width=actor.width,weights=w)
            or actor.width!=13):
            raise ValueError("failed rational model check")
        proposal=actor.read(t,hist,allow_extrapolation=True)
        if (verify(t,hist,proposal,budget=1) or len(proposal.candidates)!=16
            or original["outputs"][str(seed)]["verdict"]!=proposal.verdict):
            raise ValueError("expected the independently reproduced failure")
        all_weights.append(dict(seed=seed,weights=w,width=actor.width,
                                sha256=sha256(file.read_bytes()).hexdigest()))
    examples={root/"probefork/data/reader.json":all_weights[0],
              root/"examples/recorded/airfoil-width14.json":panel.as_dict()}
    for dest,obj in examples.items():
        if refresh:
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
        if json.loads(dest.read_text())!=obj:
            raise ValueError(f"stale export {dest}")
    return dict(source=names,query=hist,valid=asdict(prove(t,hist)),
                seed101=asdict(Witness().read(t,hist,allow_extrapolation=True)),
                certificates=all_weights)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh",action="store_true",help="replace bundled reader and example")
    args=p.parse_args()
    print(json.dumps(model_check(ROOT,refresh=args.refresh),indent=2))
