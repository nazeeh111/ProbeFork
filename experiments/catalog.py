"""Deterministic cohorts and complete public mechanisms for offline replay."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from probefork.core import Panel, Table
from probefork.generate import Family, draw, generate

from . import native


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"),allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def invariant(table:Table):
    """Necessary condition for isomorphism, including independent bit flips.

    Each row has a multiset of Hamming distances to all rows. Sort those
    lists to remove row labels. Conservatively reject equal invariants.
    """
    rows = [sum(((c>>i)&1)<<j for j,c in enumerate(table.columns)) for i in range(table.n)]
    distances = sorted(sorted((x^y).bit_count() for y in rows) for x in rows)
    return digest((table.m,distances))


def panels(record):
    if "family" in record:
        family = Family.from_dict(record["family"])
        return {name:getattr(family,name) for name in ("base","left","right","control")}
    return {"random":Panel.from_dict(record["panel"])}


def _gap(a,b,budget):
    y=native.oracle(a.n,[a.columns,b.columns],budget)[0]
    return int(y[:,0].sum() - y[:,1:].sum(axis=0).max())


def example(seed,domain,mode,n,m,budget,kind):
    stats={}
    opts = dict(domain=domain,mode=mode,n=n,m=m)
    rec = dict(opts,seed=seed,budget=budget,kind=kind)
    if kind=="ordinary":
        panel=draw(seed,**opts,extra=True)
        rec["panel"]=panel.as_dict()
    elif kind in {"paired","stress"}:
        fam=generate(seed,**opts,stats=stats,attempts=2048 if kind=="stress" else 128,
                     disjoint_at=budget if kind=="stress" else None,_gap=_gap)
        rec.update(family=fam.as_dict(),search=stats)
    else:
        raise ValueError("unknown cohort")
    tables={name:p.compile() for name,p in panels(rec).items()}
    rec["columns"]={name:t.columns for name,t in tables.items()}
    rec["invariants"]={name:invariant(t) for name,t in tables.items()}
    ref=rec.get("family",{}).get("base",rec.get("panel"))
    rec["system"]=digest([ref["apparatus"],sorted(ref["hypotheses"],key=canonical)])
    return rec


def records(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def verify_record(r):
    if "family" in r:
        Family.from_dict(r["family"]).check()
    for arm,p in panels(r).items():
        tab=p.compile()
        if tuple(r["columns"][arm])!=tab.columns or invariant(tab)!=r["invariants"][arm]:
            raise ValueError("prediction matrix changed")
    if r["kind"]=="stress":
        t=[Table(r["n"],tuple(r["columns"][x])) for x in ("left","right")]
        if _gap(*t,r["budget"])<=0:
            raise ValueError("shared optimal action in stress cohort")


def pack(path, lines):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as out, gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0,compresslevel=6) as f:
        for line in lines:
            f.write((canonical(line)+"\n").encode())

def create(out, name, spec, exclude=()):
    """Generate into a recoverable staging file, then seal to JSON Lines."""
    seen, systems=set(),set()
    def remember(r):
        seen.update(r["invariants"].values())
        systems.add(r["system"])
    for avoid in exclude:
        for r in records(avoid):
            remember(r)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    key=digest([spec,[(str(Path(p).name),hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in exclude]])
    dest=out/(name+".jsonl.gz")
    def validate(r,number):
        if r["config"]!=key or r["id"]!=f"{name}-{number:05d}":
            raise ValueError("mismatched cohort or row sequence")
        if r["system"] in systems or not seen.isdisjoint(r["invariants"].values()):
            raise ValueError("overlapping apparatus or table invariant")
        remember(r)
    if dest.exists():
        total=0
        for r in records(dest):
            validate(r,total)
            total+=1
        if total!=spec["count"]:
            raise ValueError("wrong cohort size")
        print(name,"already complete",total,flush=True)
        return
    pending=out/(name+".partial")
    count=0
    seed=spec["start"]
    previous=None
    if pending.exists():
        with pending.open() as stream:
            for line in stream:
                previous=json.loads(line)
                validate(previous,count)
                seed=previous["seed"]+1
                count+=1
        if previous:
            verify_record(previous)
    opts={k:v for k,v in spec.items() if k not in {"start","count"}}
    with pending.open("a") as stream:
        while count<spec["count"]:
            if seed>=spec["start"]+100000:
                raise RuntimeError("seed allocation exhausted")
            r=example(seed,**opts)
            seed+=1
            if r["system"] in systems or not seen.isdisjoint(r["invariants"].values()):
                continue
            r.update(config=key,id=f"{name}-{count:05d}")
            validate(r,count)
            stream.write(canonical(r)+"\n")
            stream.flush()
            count+=1
            if count%50==0:
                print(name,count,seed,flush=True)
    target=out/(name+".staged.gz")
    with pending.open() as stream:
        pack(target,(json.loads(line) for line in stream))
    if sum(1 for _ in records(target))!=spec["count"]:
        raise AssertionError("bad compressed size")
    target.rename(dest)
    print(name,count,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--exclude",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    for name,spec in json.loads(args.spec.read_text()).items():
        create(args.out,name,spec,args.exclude)
        args.exclude.append(args.out/(name+".jsonl.gz"))

if __name__=="__main__":
    main()
