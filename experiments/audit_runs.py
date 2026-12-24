"""Reconstruct random schedules and first gradients; verify training and cost accounts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import stats
from .smol import Bank
from .train import SMOL, read_pairs, scoring, restore, schedule, journey


def digest(parts):
    return hashlib.sha256(b"".join(parts)).hexdigest()


def check_first(config, data, bank, entry, batch):
    mode,seed=config["mode"],config["seed"]
    actor=scoring(mode,seed,bank)
    if sum(p.numel() for p in actor.parameters() if p.requires_grad)!=config["params"]:
        raise ValueError("unmatched parameter count")
    if mode in SMOL and digest(getattr(actor,k).numpy().tobytes() for k in Bank._fields)!=config["bank"]:
        raise ValueError("wrong source activations")
    task,pairs=data
    ix,_,rows,h,noise,partner,shuffled=batch
    cols=pairs[ix].reshape(len(rows),-1)
    reward,lp,ent,actions,_=journey(actor,mode,task,cols,rows,h,noise)
    if digest([actions.tobytes(),reward.numpy().tobytes()])!=entry["trace"]:
        raise ValueError("first actions or rewards did not replay")
    other=shuffled if mode=="smol_shuffled" else partner
    advantage=reward-.5-config["alpha"]*(reward[other]-.5)
    loss=-(advantage*lp+config["entropy"]*ent).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
    grad=digest(p.grad.numpy().tobytes() for p in actor.parameters() if p.grad is not None)
    if grad!=entry["grad"]:
        raise ValueError(f"first gradient did not replay for {mode}, seed {seed}")


def read_log(folder,stem,run):
    path=folder/(stem+".jsonl")
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    config=rows[0]["config"]
    entries=rows[1:]
    previous=0
    for entry in entries:
        if (entry["window"]!=entry["step"]-previous or entry["window"]<1 or
            entry["episodes"]!=2*config["batch"]*entry["step"]):
            raise ValueError("broken or overlapping logging windows")
        previous=entry["step"]
    if previous!=run["steps"] or entries[0]["step"]!=1:
        raise ValueError("missing initial or final checkpoint")
    if any(config[k]!=run[k] for k in ("steps","batch","lr","entropy","horizons")):
        raise ValueError("wrong training configuration")
    return config,entries


def resources(config,entries):
    def total(k):
        return sum(r["window"]*r[k]*2*config["batch"] for r in entries)
    steps=config["steps"]
    queries=round(total("tests"))
    rewarded=round(total("reward"))
    padded=sum(config["horizons"][i%len(config["horizons"])] for i in range(steps))*2*config["batch"]
    return dict(params=config["params"],steps=steps,episodes=entries[-1]["episodes"],
                padded=padded,queries=queries,rewarded=rewarded,
                wall_s=entries[-1]["wall_s"],cpu_s=entries[-1]["cpu_s"],
                first_trace=entries[0]["trace"],first_grad=entries[0]["grad"],
                exposure=entries[-1]["exposure"],trace=entries[-1]["trace"])


def audit(data, folder, bank_path, seeds, modes, run, *, gradients):
    sets={k:read_pairs(data/(k+".jsonl.gz")) for k in ("matched","unconditioned")}
    bank=Bank(*(torch.from_numpy(v) for v in _bank(bank_path)))
    rows=[]
    n,pairs=sets["matched"]
    for seed in seeds:
        memory=hashlib.sha256()
        exposure={}
        for i,draw in enumerate(schedule(seed,n,pairs,run["batch"],run["steps"],run["horizons"]),1):
            ix,_,truth,_,z,_,shuffled=draw
            if i==1:
                initial=draw
            memory.update(ix.tobytes()+truth.tobytes()+z.numpy().tobytes()+shuffled.tobytes())
            exposure[i]=memory.hexdigest()
        checks={}
        for mode in modes:
            stem=f"{mode}-{seed}"
            cfg,entries=read_log(folder,stem,run)
            _,saved=restore(folder/(stem+".safetensors"))
            if (cfg!=json.loads(saved["config"]) or cfg["seed"]!=seed or cfg["mode"]!=mode or
                saved["mode"]!=mode or int(saved["seed"])!=seed):
                raise ValueError("wrong checkpoint")
            sample=sets["unconditioned" if mode=="smol_ordinary" else "matched"]
            exp_alpha=0. if mode in {"standard","smol_standard","smol_ordinary"} else run["alpha"]
            if (digest([sample[1].tobytes()])!=cfg["tables"] or cfg["alpha"]!=exp_alpha or
                any(r["exposure"]!=exposure[r["step"]] for r in entries)):
                raise ValueError("unmatched data, gradient treatment, truths or noise")
            if gradients:
                check_first(cfg,sample,bank,entries[0],initial)
            info=resources(cfg,entries)
            checks[mode]=info
            rows.append(dict(seed=seed,mode=mode,alpha=cfg["alpha"],**info))
        for group in (("smol","smol_standard","smol_shuffled"),("paired","standard")):
            batch=[checks[k] for k in group if k in checks]
            if len(batch)>1 and (len({d["first_trace"] for d in batch})!=1 or
                    len({d["params"] for d in batch})!=1 or
                    len({d["first_grad"] for d in batch})!=len(batch)):
                raise ValueError("untreated or mismatched first update")
        print(seed,len(checks),"complete, paired exposures verified",flush=True)
    return rows


def _bank(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[k] for k in Bank._fields]


def text_audit(folder,labels,seeds,run,rows):
    base={r["seed"]:r["exposure"] for r in rows}
    result=[]
    for label in labels:
        for seed in seeds:
            info=[]
            for method in ("paired","standard"):
                stem=f"{label}-{method}-{seed}"
                cfg,entries=read_log(folder,stem,run)
                r=resources(cfg,entries)
                if (cfg["label"]!=label or cfg["method"]!=method or r["exposure"]!=base[seed] or
                    cfg["alpha"]!=(run["alpha"] if method=="paired" else 0.) or
                    digest([(folder/(stem+".safetensors")).read_bytes()])!=entries[-1]["sha256"]):
                    raise ValueError("invalid text training record")
                info.append(r)
                result.append(dict(seed=seed,mode=f"{label}_{method}",alpha=cfg["alpha"],**r))
            a,b=info
            if a["first_trace"]!=b["first_trace"] or a["first_grad"]==b["first_grad"] or a["params"]!=b["params"]:
                raise ValueError("text policy mismatch")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("bank",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",type=int,nargs="+")
    p.add_argument("--text",type=Path)
    p.add_argument("--gradients",action="store_true",
                   help="bit-exact first batch audit, requires same CPU and PyTorch backend")
    args=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    run=json.loads((stats.SPEC/"run.json").read_text())
    seeds=args.seeds or run["seeds"]
    rows=audit(args.data,args.weights,args.bank,seeds,run["modes"],run,gradients=args.gradients)
    stats.dump(args.out/"training.csv",rows)
    if args.text:
        from .text_eval import BANKS
        stats.dump(args.out/"text_training.csv",text_audit(args.text,BANKS,seeds,run,rows))


if __name__=="__main__":
    main()
