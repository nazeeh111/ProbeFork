"""Evaluate frozen answer tables from the exploratory text policies."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from . import stats
from .evaluate import learned, replay
from .merge import load, write_npz
from .text_policy import agent

BANKS = ("smol", "qwen", "smol-rich", "qwen-rich")


class Scores:
    """Inference by a single logit calculation across the full prompt grid."""

    def __init__(self, index, logits, rich):
        self.index = index
        self.margin = logits[:,0] - logits[:,1]
        self.rich = rich

    def __call__(self, x, mask):
        h,a,b = x[...,32]*8, x[...,2]*16, x[...,3]*16
        rows = self.index[h.long(),a.long(),b.long()]
        if self.rich:
            counts = (x[...,18:20]-x[...,20:22]) * (x[...,33:34]*25)
            rows = 4*rows + counts.round().sum(-1).clamp_max(3).long()
        if (rows[mask]<0).any():
            raise ValueError("no prompt for this split")
        return self.margin[rows.masked_fill(~mask,0)].masked_fill(~mask,-1e9)


@torch.no_grad()
def prompts(banks, weights, seeds, out, labels=BANKS):
    models = {}
    for label in labels:
        bank = banks/(label+".npz")
        source = hashlib.sha256(bank.read_bytes()).hexdigest()
        actor = agent(bank,seed=0).eval()
        all_scores = {label+"_frozen":actor.answer_logits()}
        for seed in seeds:
            for mode in ("paired","standard"):
                file = weights/f"{label}-{mode}-{seed}.safetensors"
                log = file.with_suffix(".jsonl").read_text().splitlines()
                cfg, last = json.loads(log[0])["config"], json.loads(log[-1])
                if (cfg["seed"]!=seed or cfg["method"]!=mode or cfg["label"]!=label
                    or cfg["source"]!=source or last["step"]!=cfg["steps"]
                    or last["sha256"]!=hashlib.sha256(file.read_bytes()).hexdigest()):
                    raise ValueError(f"wrong checkpoint {file}")
                actor.load_state_dict(load_file(str(file)),strict=True)
                logits = actor.answer_logits()
                if not torch.isfinite(logits).all() or torch.equal(logits,all_scores[label+"_frozen"]):
                    raise ValueError(f"invalid or unchanged answer logits {file}")
                all_scores[f"{label}_{mode}:{seed}"] = logits
        write_npz(out/(label+".npz"),names=np.asarray(list(all_scores)),
                  logits=torch.stack(list(all_scores.values())).numpy(),contexts=np.asarray(actor.contexts))
        for name, z in all_scores.items():
            models[name] = Scores(actor.index,z,actor.rich)
    return models


def comparisons(b, name):
    if b != "avg":
        return []
    pairs = []
    for key in BANKS:
        a=key+"_paired"
        pairs.extend([(a,key+"_frozen"),(a,key+"_standard"),(a,"rollout")])
    for key in ("smol","qwen"):
        pairs.append((key+"-rich_paired",key+"_paired"))
    return pairs


def run(models, source, out, cohorts):
    for name in cohorts:
        for b in (3,4):
            ordinary = name.startswith("raw-")
            roots = {}
            for arm in (["random"] if ordinary else ["left","right","base","control"]):
                file = f"{name}-{b}-{arm}.npz"
                d=load(source/file)
                if d["cell"].shape[1]!=16:
                    raise ValueError("only 16-row tasks have defined prompts")
                cols = d["columns"]
                # Include only the six classical policies as local references.
                k = list(d["names"]).index("random:0")
                names = list(d["names"][:k])
                traces, lives = list(d["traces"][:k]), list(d["live"][:k])
                for key,model in models.items():
                    path=learned(model,"text",16,cols,b)
                    live,cell,_=replay(16,cols,path)
                    if not np.array_equal(cell,d["cell"]) or ((live==cell).sum(1)>d["q"][:,0]).any():
                        raise ValueError("upper bound or signature mismatch")
                    if "-rich" not in key and arm=="left":
                        roots[key]=path[:,0,0]
                    if "-rich" not in key and arm=="right" and not np.array_equal(roots[key],path[:,0,0]):
                        raise ValueError("short prompt distinguished matched roots")
                    names.append(key)
                    traces.append(path)
                    lives.append(live)
                d.update(names=np.asarray(names),traces=np.stack(traces),live=np.stack(lives))
                write_npz(out/file,**d)
                print(file,len(names),"paths replayed per truth",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("banks",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--models",choices=BANKS,nargs="+",default=BANKS)
    p.add_argument("--cohorts",nargs="+")
    p.add_argument("--tables-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = json.loads((stats.SPEC/"test.json").read_text())
    cohorts=args.cohorts or [k for k,v in spec.items() if v["n"]==16]
    seeds=args.seeds or json.loads((stats.SPEC/"run.json").read_text())["seeds"]
    if not args.tables_only:
        models=prompts(args.banks,args.weights,seeds,args.out/"logits",args.models)
        run(models,args.reference,args.out/"paths",cohorts)
    stats.analyze(args.out/"paths",args.out/"tables",cohorts=cohorts,comparisons=comparisons)


if __name__ == "__main__":
    main()
