"""Adversarial replay and exact one-error certification on real held-out menus."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import gzip
import json
from pathlib import Path

from probefork import Oracle, Table, prove, verify
from probefork.policies import Planner
from probefork.robust import ErrorOracle, check_collision, collision, support


def reduced(table,truth):
    """Remove the entire correct full signature, even when more than one row shares it."""
    rows=table.rows()
    keep=[r for r in rows if r!=rows[truth]]
    return Table(len(keep),tuple(sum(row[j]<<i for i,row in enumerate(keep)) for j in range(table.m)))


def adversary(model,world,h,b,flip):
    actor=Planner(model,"rollout",b)
    history=()
    for t in range(b):
        j=actor.choose(model.survivors(history),b-t)
        if j is None:
            break
        bit=world.read(h,j)^int(flip and t==0)
        history+=((j,bit),)
    report=prove(model,history)
    if not verify(model,history,report,budget=b):
        raise ValueError("incorrect nominal proof")
    if not history or len(model.blocks)<=1:
        raise ValueError("nontrivial case needed")
    if flip:
        if h in report.candidates:
            raise ValueError("a false first bit retained the truth")
        remaining=support(model,history).possible
        if not remaining>>h&1 or any(not remaining&~block for block in model.blocks):
            raise ValueError("a splitting-only trajectory achieved one-error resolution")
    return dict(history=history,verdict=report.verdict,candidates=report.candidates)


def entire_menu(t):
    """For every truth, count error positions permitting unconditional certification."""
    rows=t.rows()
    recover=[]
    for row in rows:
        works=[]
        for flip in range(-1,t.m):
            observed=tuple(x^int(j==flip) for j,x in enumerate(row))
            ok=all(r==row or sum(a!=b for a,b in zip(r,observed,strict=True))>1 for r in rows)
            works.append(int(ok))
        recover.append(works)
    return recover


def check(t,b,ident,arm,expand=False):
    planner=ErrorOracle(t)
    value,root=planner.solve(b)
    if expand:
        plain,target=planner.expanded()
        if Oracle(plain,target).value(b)!=value:
            raise AssertionError("disagreement with explicit worlds")
    proof=collision(t)
    if proof and not check_collision(t,(),proof):
        raise ValueError("invalid common completion")
    works=entire_menu(t)
    full=sum(r[0]*planner.clean+sum(r[1:]) for r in works)
    if (full==planner.total)!=(proof is None) or full<value.solved:
        raise ValueError("full and finite tests disagree")
    clean_all=sum(r[0] for r in works)
    raw={"id":ident,"arm":arm,"budget":b,"total":planner.total,"clean_weight":planner.clean,
         "optimal":value.solved,"cost":-value.neg_cost,"first":root,"expanded_check":expand,
         "full":full,"recover":works,"collision":asdict(proof) if proof else None}
    row={"one_error_optimal":value.solved/planner.total,"tests":-value.neg_cost/planner.total,
         "full_one_error":full/planner.total,"full_clean":clean_all/t.n,
         "no_guarantee":int(bool(proof))}
    for tag in ("first_flip","omitted"):
        cases=[]
        for i in range(t.n):
            menu=t if tag=="first_flip" else reduced(t,i)
            cases.append(adversary(menu,t,i,b,tag=="first_flip"))
        raw[tag]=cases
        for status in ("identified","ambiguous","unresolved"):
            row[tag+"_"+status]=sum(c["verdict"]==status for c in cases)/len(cases)
    return raw,row


def study(source,out,name,limit=None):
    out.mkdir(exist_ok=True,parents=True)
    file=out/f"{name}.jsonl.gz"
    temp=file.with_suffix(".pending")
    totals={b:Counter() for b in (3,4)}
    n=0
    with gzip.open(source/f"{name}.jsonl.gz","rt") as data,temp.open("xb") as sink, \
            gzip.GzipFile(filename="",fileobj=sink,mode="wb",mtime=0) as stream:
        for i,line in enumerate(data):
            if limit and i>=limit:
                break
            r=json.loads(line)
            for arm in ("left","right"):
                t=Table(r["n"],tuple(r["columns"][arm]))
                n+=1
                for b in totals:
                    raw,row=check(t,b,r["id"],arm,expand=i%20==0)
                    totals[b].update(row)
                    stream.write((json.dumps(raw,sort_keys=True,separators=(",",":"))+"\n").encode())
            if (i+1)%40==0:
                print(name,i+1,flush=True)
    if file.exists():
        if file.read_bytes()!=temp.read_bytes():
            raise ValueError(f"rerun differed for {name}")
        temp.unlink()
    else:
        temp.rename(file)
    if not n:
        raise ValueError("empty study")
    return [dict(cohort=name,budget=b,systems=n//2,**{k:v/n for k,v in c.items()}) for b,c in totals.items()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    rows=[]
    for name in ("optics","circuit"):
        rows+=study(a.data,a.out,name,a.limit)
    with (a.out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows,indent=1))


if __name__=="__main__":
    main()
