"""Hold the task and its optimum fixed while changing whether twins need distinct roots."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import islice
import hashlib
import json
from pathlib import Path
from random import Random
import time

import numpy as np

from probefork import Family
from probefork.core import partition
from probefork.domains import circuit
from probefork.generate import _candidates, _library, _panel, stratified

from .catalog import canonical, digest, invariant, pack, records
from .native import oracle

SOURCES = ("split","shared")
SIDES = ("left","right")
SPEC = Path(__file__).with_name("contexts.json")


def replacements(base, cols, x, y, n):
    """One changed output stimulus, matched positive count, unchanged target groups."""
    old=partition(n,tuple(cols))
    new=partition(n,(*cols,x))
    # Keeping old cells and the two taps fixes both new partitions.
    allowed=[c for c in base if c not in cols and stratified([c],new,x,y)]
    for i,original in enumerate(cols):
        for c in allowed:
            if c.bit_count()!=original.bit_count():
                continue
            updated=cols[:i]+[c]+cols[i+1:]
            if partition(n,tuple(updated))==old:
                yield i,updated


def construct(bank, old, extra, source, taps, order, flips, slot, swap, orientation):
    """Apply identical presentation choices to both contexts and all arm pairs."""
    shared=[(old[source[j]][0],old[source[j]][1]^flips[j]) for j in order]
    arms={}
    for name,mask in zip(("left","right","control"),(taps[swap],taps[1-swap],taps[2]),strict=True):
        probe,inversion=extra[mask]
        arms[name]=[probe,inversion^orientation]
    family=Family.from_dict(dict(base=_panel(bank,shared).as_dict(),arms=arms,slot=slot))
    panels={key:getattr(family,key).compile() for key in ("base","left","right","control")}
    return dict(family=family.as_dict(),columns={k:t.columns for k,t in panels.items()},
                invariants={k:invariant(t) for k,t in panels.items()})


def compare(n,pairs,h):
    """A split pair has no common count-optimal root. Ties always count."""
    m=len(pairs[0][0])+1
    cols=[c+[e] for c,x,y,_ in pairs for e in (x,y)]
    q=oracle(n,cols,h)[0].reshape(-1,2,m+1)
    return q[:,:,0],(q[:,:,0,None]==q[:,:,1:]).all(1).any(1)


def propose(seed, budget, n, m, counts):
    """First accepted substitution on one independently drawn physical chip."""
    rng=Random(seed)
    bank=circuit.bank(rng,n)
    counts.update(banks=1)
    if bank is None:
        return
    old,extra=_library(bank)
    pairs=list(islice(_candidates(rng,n,m,old,extra),48))
    if not pairs:
        return
    score,overlap=compare(n,pairs,budget)
    counts.update(eligible=len(pairs),disjoint=int((~overlap).sum()))
    for index in np.flatnonzero(~overlap):
        cols,x,y,w=pairs[index]
        candidates=list(replacements(old,cols,x,y,n))
        if not candidates:
            continue
        counts.update(proposed=len(candidates))
        val, common=compare(n,[(c,x,y,w) for _,c in candidates],budget)
        match=common & (val==score[index]).all(1)
        if not match.any():
            continue
        counts.update(matching=int(match.sum()))
        changed, other=candidates[rng.choice(np.flatnonzero(match).tolist())]
        # Cuts are canonical up to polarity. An output can coincide with
        # the control tap even when the two wires are different. Reject the
        # draw here to keep the family contract and previous draws intact.
        if w in other:
            counts.update(duplicate_control=1)
            return None
        order=rng.sample(range(m),m)
        flips=[rng.randrange(2) for _ in range(m)]
        slot,swap,turn=rng.randrange(m+1),rng.randrange(2),rng.randrange(2)
        arms={name:construct(bank,old,extra,menu,(x,y,w),order,flips,slot,swap,turn)
              for name,menu in zip(SOURCES,(cols,other),strict=True)}
        position=order.index(changed)
        system=digest([bank["apparatus"], sorted(bank["hypotheses"],key=canonical)])
        return dict(seed=seed,system=system,n=n,m=m,budget=budget,changed=position,
                    slot=slot,contexts=arms)


def verify(row, *, reference=False):
    """Validate a serialized pair of matched families, including root restrictions."""
    if reference:
        from probefork import Oracle
    tables=[]
    originals=[]
    n=row["n"]
    for name in SOURCES:
        source=row["contexts"][name]
        family=Family.from_dict(source["family"])
        family.check()
        tab={k:getattr(family,k).compile() for k in ("base","left","right","control")}
        if (family.slot!=row["slot"] or any(tuple(source["columns"][k])!=t.columns or
                source["invariants"][k]!=invariant(t) or t.n!=n for k,t in tab.items())):
            raise ValueError("response archive changed")
        tables.append(tab)
        originals.append(family.as_dict())
    a,b=originals
    c,d=a["base"],b["base"]
    pos=row["changed"]
    if (a["arms"]!=b["arms"] or c["domain"]!="circuit" or
        any(c[k]!=d[k] for k in ("hypotheses","apparatus","domain"))
        or digest([c["apparatus"], sorted(c["hypotheses"],key=canonical)])!=row["system"]
        or [i for i,(u,v) in enumerate(zip(c["probes"],d["probes"],strict=True)) if u!=v]!=[pos]
        or c["probes"][pos]["wire"]!=d["probes"][pos]["wire"]
        or any(u!=v and i!=pos for i,(u,v) in enumerate(zip(c["invert"],d["invert"],strict=True)))):
        raise ValueError("expected a single shared-context change")
    for k,t in tables[0].items():
        u=tables[1][k]
        changes=[j for j,(x,y) in enumerate(zip(t.columns,u.columns,strict=True)) if x!=y]
        j=pos+int(k!="base" and row["slot"]<=pos)
        if (u.blocks!=t.blocks or changes!=[j] or
                t.columns[j].bit_count()!=u.columns[j].bit_count()):
            raise ValueError("context changed resolution or marginal counts")
    q=oracle(n,[t[k].columns for t in tables for k in SIDES],row["budget"])[0]
    if reference:
        for i,t in enumerate(tables):
            for j,k in enumerate(SIDES):
                opt=Oracle(t[k])
                expected=[x.solved for x in (opt.value(row["budget"]),*opt.q(row["budget"]))]
                if list(q[2*i+j])!=expected:
                    raise ValueError("reference solver disagrees")
    gap=q[:,0].reshape(2,2).sum(1)-q[:,1:].reshape(2,2,-1).sum(1).max(1)
    if not np.array_equal(q[:2,0],q[2:,0]) or not gap[0]>0==gap[1]:
        raise ValueError("inconsistent curriculum assignment")
    return q.tolist()


def exclude(folder,recordings):
    systems,seen=set(),set()
    for root in (folder,recordings):
        if not root.is_dir():
            raise FileNotFoundError(root)
        for file in sorted(root.glob("*.jsonl.gz")):
            for entry in records(file):
                if "system" in entry:
                    systems.add(entry["system"])
                seen.update(entry["invariants"].values())
    return systems,seen


def keys(row):
    return set(v for record in row["contexts"].values() for v in record["invariants"].values())


def remember(row,systems,seen):
    if row["system"] in systems or not seen.isdisjoint(keys(row)):
        raise ValueError("repeated training apparatus or table")
    systems.add(row["system"])
    seen.update(keys(row))

def build(folder, name, spec, systems, seen, *, verify_only=False, reference=False):
    """Incremental search. The next seed follows the last verified record."""
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(name+".jsonl.gz")
    pending=folder/(name+".partial")
    staged=folder/(name+".staged.gz")
    config=digest([name,spec])
    start,cpu=time.monotonic(),time.process_time()
    counts=Counter()
    count=0
    seed=spec["start"]
    last=None
    def check(record, ordinal):
        if (record["config"]!=config or record["id"]!=f"{name}-{ordinal:05d}" or
            record["budget"]!=spec["budget"] or record["n"]!=16 or record["m"]!=6):
            raise ValueError("wrong context assignment")
        remember(record,systems,seen)
    if dest.exists():
        for row in records(dest):
            check(row,count)
            if verify_only:
                verify(row,reference=reference)
            count+=1
        if count!=spec["count"]:
            raise ValueError("incomplete archive")
        print(name,count,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
        return
    if verify_only:
        raise FileNotFoundError(dest)
    if pending.exists():
        with pending.open() as stream:
            for line in stream:
                last=json.loads(line)
                check(last,count)
                count+=1
        if last is not None:
            verify(last)
            seed=last["seed"]+1
            counts=Counter(last["search"])
            if canonical(propose(last["seed"],spec["budget"],16,6,Counter()))!=canonical(
                {k:v for k,v in last.items() if k not in ("id","config","search")}):
                raise ValueError("cannot reproduce the last recorded system")
    with pending.open("a") as out:
        while count<spec["count"]:
            if seed>=spec["start"]+500000:
                raise RuntimeError("seed allocation exhausted")
            row=propose(seed,spec["budget"],16,6,counts)
            seed+=1
            if not row:
                continue
            if row["system"] in systems or not seen.isdisjoint(keys(row)):
                counts.update(collisions=1)
                continue
            row.update(id=f"{name}-{count:05d}",config=config,search=dict(counts))
            check(row,count)
            verify(row)
            out.write(canonical(row)+"\n")
            out.flush()
            count+=1
            if count==1 or count%16==0:
                print(name,count,dict(counts),round(time.process_time()-cpu,2),"cpu",
                      round(time.monotonic()-start,2),"wall",flush=True)
    if not staged.exists():
        with pending.open() as data:
            pack(staged,(json.loads(line) for line in data))
    with pending.open() as data:
        for line,stored in zip(data,records(staged),strict=True):
            if json.loads(line)!=stored:
                raise ValueError("saved design mismatch")
    staged.rename(dest)
    print(name,count,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--data",type=Path,default=Path("results/datasets"))
    parser.add_argument("--recordings",type=Path,default=Path("results/recordings/data"))
    parser.add_argument("--spec",type=Path,default=SPEC)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--reference",action="store_true")
    args=parser.parse_args()
    systems,seen=exclude(args.data,args.recordings)
    for name,spec in json.loads(args.spec.read_text()).items():
        build(args.folder,name,spec,systems,seen,
              verify_only=args.verify_only,reference=args.reference)


if __name__=="__main__":
    main()
