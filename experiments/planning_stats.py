"""Additional diagnostics for public-state planning, using only exported arrays.

All intervals are descriptive. Certification bounds use simulated policies and
a leaf capacity bound. Exact dynamic programming is used only for adjudication.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from . import stats

CASES=("optics","stress-circuit","stress-optics","repoptics")
STRESS={"stress-circuit":3,"stress-optics":4}


def advantage_bounds(panel):
    """Compare the selected action to each shared action with common terms canceled."""
    low=panel["lower"].astype(np.int32)
    high=panel["upper"].astype(np.int32)[None,:,:]
    root=panel["traces"][-len(low):,:,0,0].astype(int)
    if (not np.array_equal(panel["rollouts"],panel["names"][-len(low):])
            or root.min()<0 or (low>high).any()):
        raise ValueError("rollout indexing or bound error")
    picked_low=np.take_along_axis(low,root[:,:,None],axis=-1)
    picked_high=np.take_along_axis(high,root[:,:,None],axis=-1)
    same=np.arange(low.shape[2])==root[:,:,None]
    if not np.array_equal(picked_low[:,:,0],low.max(2)):
        raise ValueError("a rollout missed its own lower bound")
    return np.where(same,0,picked_low-high),np.where(same,0,picked_high-low)


def bounds(left,right):
    n=left["cell"].shape[1]
    q=[p["q"][:,1:] for p in (left,right)]
    if any(np.any(p["lower"]>v) or np.any(p["upper"]<v)
           for p,v in zip((left,right),q,strict=True)):
        raise ValueError("invalid one-sided root limits")
    a,b=map(advantage_bounds,(left,right))
    lo,hi=((x+y).min(2)/(2*n) for x,y in zip(a,b,strict=True))
    margins=stats.paired_metrics(left,right)["margin"][-len(lo):]
    if np.any(lo>margins) or np.any(margins>hi):
        raise ValueError("root advantage outside certified bounds")
    return {"lower_margin":lo,"upper_margin":hi,"prove_improvement":lo>0,
            "prove_no_improvement":hi<=0,"settled":(lo>0)|(hi<=0)}


def compare_paths(data,other):
    """Different batching can break ties. Count differences explicitly."""
    if any(not np.array_equal(data[k],other[k]) for k in ("ids","columns","cell","q","cost","slot")):
        raise ValueError("main and planning contexts differ")
    ref={name:i for i,name in enumerate(other["names"])}
    tally=Counter()
    for i,name in enumerate(data["names"]):
        source="rollout" if name=="step_entropy" else name
        if source not in ref:
            continue
        sel=ref[source]
        a,b=data["traces"][i],other["traces"][sel]
        w=data["live"][i]==data["cell"]
        v=other["live"][sel]==other["cell"]
        if name in ("step_entropy","classes","ec2","entropy") and not np.array_equal(a,b):
            raise ValueError("classical reference changed")
        tally.update(trajectories=len(w.ravel()),paths_changed=int((a!=b).any(2).sum()),
                     outcomes_changed=int((w!=v).sum()),delta=int(w.sum())-int(v.sum()),
                     changed_counts=int((w.sum(1)!=v.sum(1)).sum()),
                     changed_roots=int((a[:,0,0]!=b[:,0,0]).sum()))
    return dict(tally)


def verify_review(folder,rows):
    """Check the two reported stress scenarios against a separate implementation."""
    audit=folder/"audit/review/planning.json"
    if not audit.is_file():
        return
    raw=json.loads(audit.read_text())["cohorts"]
    for row in rows:
        name,b,mode=row["cohort"],row["budget"],row["policy"]
        if name not in STRESS or b!=STRESS[name] or mode not in raw[name]["policies"]:
            continue
        old=raw[name]["policies"][mode]
        x=old["margin"]
        for field,expect in (("success",old["success"]),("switch",old["switches"]),
                            ("tests",old["tests"]),("margin",x["value_pp"]/100),
                            ("lo",x["lo_pp"]/100),("hi",x["hi_pp"]/100)):
            if abs(row[field]-expect)>1e-10:
                raise ValueError(f"independent planning discrepancy at {name} {mode} {field}")


def analysis(folder,results,cohorts=CASES):
    tables=defaultdict(list)
    for cohort in cohorts:
        across=[]
        for b in (3,4):
            panels=[]
            for k in ("left","right"):
                file=f"{cohort}-{b}-{k}.npz"
                p=stats.read(folder/"paths"/file)
                panels.append(p)
                main=results/"paths"/file
                if main.is_file():
                    tables["batching"].append(dict(file=file,**compare_paths(p,stats.read(main))))
                tables["state_counts"].append(dict(file=file,menus=len(p["ids"]),
                    nodes=p["nodes"].sum(),mean_states=p["nodes"].sum()/len(p["ids"]),
                    open_by_depth=" ".join(map(str,p["nodes"]))))
            pair=stats.paired_metrics(*panels)
            if cohort in STRESS and b==STRESS[cohort] and not pair["disjoint"].all():
                raise ValueError("not a stress case")
            rate=stats.avg(*map(stats.outcomes,panels))
            # If the entire deployed tree outperforms an optimal shared root
            # with perfect continuations, a fortiori the opening decision does.
            realized=rate["success"]-pair["common"]
            if np.any(realized>pair["margin"]) or np.any(pair["margin"]>pair["attainable"]-pair["common"]):
                raise ValueError("invalid root decomposition")
            pair["realized"]=realized
            pair["tail_loss"]=pair["margin"]-realized
            pair["realized_win"]=(realized>0).astype(float)
            across.append((pair,rate))
            names=panels[0]["names"]
            limits=bounds(*panels)
            for mode,ix in stats.groups(panels[0]["rollouts"]).items():
                tables["certified"].append(dict(cohort=cohort,budget=b,policy=mode,
                    **{key:x[ix].mean() for key,x in limits.items()}))
        joint=[stats.avg(x,y) for x,y in zip(*across,strict=True)]
        # Don't pool the selected challenge horizon with its unselected counterpart
        # when drawing conclusions. An average is provided only for reproducibility.
        for b,(pair,rate) in zip((3,4,"avg"),(*across,joint),strict=True):
            for mode,ix in stats.groups(names).items():
                row=dict(cohort=cohort,budget=b,policy=mode,success=rate["success"][ix].mean(),
                         tests=rate["tests"][ix].mean(),switch=pair["switch"][ix].mean(),
                         both_optimal=pair["both_optimal"][ix].mean(),margin=pair["margin"][ix].mean(),
                         **stats.interval(pair["margin"][ix]))
                tables["margins"].append(row)
                tables["realized"].append(dict(cohort=cohort,budget=b,policy=mode,
                    shared=pair["common"][ix].mean(),optimal=pair["attainable"][ix].mean(),
                    gain=pair["realized"][ix].mean(),wins=pair["realized_win"][ix].mean(),
                    tail_loss=pair["tail_loss"][ix].mean(),**stats.interval(pair["realized"][ix])))
            by=stats.groups(names)
            for left,right in (("step_smol_summary","smol_summary"),
                               ("step_smol","step_smol_summary"),("step_smol","step_smol_init"),
                               ("step_hybrid","step_classical"),("step_smol","step_entropy")):
                for metric,source in (("margin",pair),("success",rate)):
                    diff=source[metric][by[left]]-source[metric][by[right]]
                    tables["additional"].append(dict(cohort=cohort,budget=b,a=left,b=right,
                        metric=metric,diff=diff.mean(),**stats.interval(diff)))
    verify_review(results,tables["margins"])
    for key,rows in tables.items():
        stats.dump(folder/"tables"/(key+".csv"),rows)
    print("Validated all root bounds and stress-test estimates on",len(cohorts),"cohorts.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--cohorts",nargs="+",choices=CASES,default=CASES)
    args=parser.parse_args()
    analysis(args.folder,args.results,args.cohorts)
