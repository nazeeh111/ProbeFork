"""Aggregate raw neural reports, grade exact proof errors and measure calibration."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .stats import SPEC, dump, read, interval


def probabilities(z, temp):
    if not np.isfinite(z).all() or not np.isfinite(temp).all() or np.min(temp) <= 0:
        raise ValueError("nonfinite inputs")
    scaled = z.astype(float)/np.asarray(temp)[:,None,None,None]
    a = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    return a/a.sum(axis=-1, keepdims=True)


def calibration(p, truth, num_bins=10):
    if p.shape != (*truth.shape,3) or not np.allclose(p.sum(-1),1) or np.min(p)<0:
        raise ValueError("expected a distribution for each report")
    choice = p.argmax(-1)
    confidence = p.max(-1)
    correct = choice == truth
    n = correct.size
    intervals = []
    ece = 0
    bins = np.minimum((confidence*num_bins).astype(int), num_bins-1)
    for i in range(num_bins):
        take = bins == i
        hits = int(take.sum())
        conf = confidence[take].mean() if hits else None
        frac = correct[take].mean() if hits else None
        if hits:
            ece += hits*abs(conf-frac)/n
        intervals.append(dict(bin=i,n=hits,confidence=conf,accuracy=frac))
    target = np.eye(3)[truth]
    brier = np.sum((p-target)**2, axis=-1).mean()
    pt = np.take_along_axis(p,truth[...,None],axis=-1)
    nll = -np.log(np.maximum(pt,np.finfo(float).tiny)).mean()
    confident = confidence>=.95
    nconf = int(confident.sum())
    return dict(n=n,accuracy=correct.mean(),brier=brier,nll=nll,ece10=ece,
                confidence=confidence.mean(),high_confidence=nconf/n,
                wrong_high=((~correct)&confident).mean(),
                error_given_high=(~correct[confident]).mean() if nconf else None), intervals


def join(reports):
    ref = reports[0]
    if any(not np.array_equal(r[k],ref[k]) for r in reports for k in ("ids","seeds","temperature")):
        raise ValueError("reader, system or calibration mismatch")
    return {k:np.concatenate([r[k] for r in reports],axis=2) if ref[k].ndim>=3 else ref[k]
            for k in ref}


def grade(reports,paths):
    if not np.array_equal(reports["ids"],paths["ids"]):
        raise ValueError("incompatible selectors")
    names = list(paths["names"])
    live = paths["live"][[names.index(f"smol:{s}") for s in reports["seeds"]]]
    cell = paths["cell"][None,...]
    expected = np.where(live!=cell,2,np.where(np.bitwise_count(cell)==1,0,1))
    pred = reports["proposal"]
    kind = reports["logits"].argmax(-1)
    if np.any(pred >= (1<<live.shape[-1])):
        raise ValueError("proposed non-existent row")
    sep = reports["separator"]
    # A separator is required only for a claim of unresolved status.
    seen = paths["columns"][np.arange(cell.shape[1])[None,:,None],sep]
    split = ((seen & pred) != 0) & ((seen & pred) != pred)
    ok = (kind==expected) & (pred==live) & np.where(kind==2,(sep>=0)&split,sep==-1)
    if not np.array_equal(expected,reports["truth"]) or not np.array_equal(ok,reports["accepted"]):
        raise ValueError("incorrect report labels")
    return dict(**reports,correct_set=pred==live)


def evaluate(tables, name, budget, panel, reports, ci=False):
    info = dict(cohort=name, budget=budget, panel=panel)
    truth, accepted, z = reports["truth"], reports["accepted"], reports["logits"]
    claim = z.argmax(-1)
    metrics = dict(accepted=accepted,exact_set=reports["correct_set"],
                   exact_selector=truth!=2,verified_resolution=(claim!=2)&accepted,
                   verified_id=(claim==0)&accepted,verified_ambiguity=(claim==1)&accepted,
                   overclaim=(claim!=2)&~accepted, false_id=(claim==0)&~accepted,
                   false_ambiguity=(claim==1)&~accepted,
                   unsupported_kind=(claim!=2)&(claim!=truth),
                   premature=(claim!=2)&(truth==2),
                   underclaim=(claim==2)&(truth!=2),
                   abstaining=(claim==2),claim_id=claim==0,claim_ambiguity=claim==1,
                   reward=np.where(accepted,claim!=2,-1))
    row = {k:v.mean() for k,v in metrics.items()}
    row["precision_id"]=row["verified_id"]/row["claim_id"] if row["claim_id"] else None
    row["precision_ambiguity"]=(row["verified_ambiguity"]/row["claim_ambiguity"]
                              if row["claim_ambiguity"] else None)
    row["false_id_rate_nonid"] = ((claim==0) & (truth!=0)).sum()/max(1,(truth!=0).sum())
    tables["reports"].append(dict(**info,n=truth.size,**row))
    if ci:
        for key in ("verified_resolution","accepted","overclaim","false_id"):
            m=metrics[key].mean(axis=-1)
            tables["report_intervals"].append(dict(**info,metric=key,value=m.mean(),**interval(m)))
    for k in range(3):
        for j in range(3):
            tables["confusion"].append(dict(**info,true=k,claim=j,
              count=int(((truth==k)&(claim==j)).sum()),accepted=int(((truth==k)&(claim==j)&accepted).sum())))
    for calibrated in (False,True):
        temp=reports["temperature"]
        p=probabilities(z,temp if calibrated else np.ones_like(temp))
        scores, bins=calibration(p,truth)
        variant=dict(**info,temperature="fitted" if calibrated else "raw")
        tables["calibration"].append(dict(**variant,**scores))
        for values in bins:
            tables["bins"].append(dict(**variant,**values))


def run(path, reader, out, cohorts=None):
    tables=defaultdict(list)
    for name, cfg in json.loads((SPEC/"test.json").read_text()).items():
        if cohorts and name not in cohorts:
            continue
        ordinary=cfg["kind"]=="ordinary"
        arms=["random"] if ordinary else ["left","right","base","control"]
        buckets=[]
        for b in (3,4):
            parts=[]
            for arm in arms:
                file=f"{name}-{b}-{arm}.npz"
                d=grade(read(reader/file),read(path/file))
                if arm in {"random","left","right"}:
                    parts.append(d)
                else:
                    evaluate(tables,name,b,arm,d)
            merged=join(parts)
            evaluate(tables,name,b,"study",merged)
            buckets.append(merged)
        evaluate(tables,name,"avg","study",join(buckets),ci=True)
        print(name,"report scores verified",flush=True)
    for key, rows in tables.items():
        dump(out/f"{key}.csv",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path)
    p.add_argument("reader",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cohorts",nargs="+")
    a=p.parse_args()
    run(a.paths,a.reader,a.out,a.cohorts)


if __name__=="__main__":
    main()
