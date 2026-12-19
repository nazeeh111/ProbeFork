"""Finite replication of the seed and lifted statements in docs/hierarchy.md."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from probefork.hierarchy import parity_circuit, diffraction, lift
from probefork.oracle import Oracle, blind_regret
from .replicate import Planner, simulate

ROOT=Path(__file__).resolve().parents[1]


def require(value):
    if not value:
        raise ValueError("finite witness does not support the stated equality")


def check_profiles(a, b, k):
    require(len(a)==len(b)>0)
    m=len(a[0])
    for size in range(m+1):
        for cols in combinations(range(m),size):
            def count(rows):
                return Counter(tuple(r[j] for j in cols) for r in rows)
            ha,hb=count(a),count(b)
            require(sorted(ha.values())==sorted(hb.values()))
            if size<=k:
                require(ha==hb)
    return 2**m


def check_seed(n):
    stem="switch" if n==16 else "spectrum"
    a,b=lift(2,n)
    for d,system in (("circuit",parity_circuit(n)),("optics",diffraction(n))):
        system.check()
        if d=="circuit":
            require(json.loads((ROOT/f"examples/circuit/{stem}.json").read_text())==system.as_dict())
        for label,p,t in (("plus",system.left,a),("minus",system.right,b)):
            if d=="optics":
                require(json.loads((ROOT/f"examples/optics/{stem}-{label}.json").read_text())==p.as_dict())
            rows=simulate(p.as_dict())
            require(tuple(tuple(map(int,row)) for row in rows)==t.rows())
            planner=Planner(rows)
            q=[planner.force(planner.all,3,j)[0] for j in range(t.m)]
            require(q==[v.solved for v in Oracle(t).q(3)])
            pinned = {16:{"plus":[4,4,4,5,3],"minus":[3,4,4,3,3]},
                      10:{"plus":[6,6,5,6,7],"minus":[6,6,5,6,6]}}
            require(q==pinned[n][label])
    def certify(rows,tree):
        def address(row):
            i=0
            for _ in range(3):
                i=2*i+1+row["abcde".index(tree[i])]
            return i
        return sum(v==1 for v in Counter(map(address,rows)).values())
    cases={"bcaadee":(4,4),"debbcae":(5,3)} if n==16 else {"ecaabdc":(7,6)}
    for tree,answers in cases.items():
        require(tuple(certify(t.rows(),tree) for t in (a,b))==answers)
    if n==16:
        require(32*blind_regret(a,b,3)==1)
        # Either stronger information model decodes the arm before an
        # irrevocable first seed choice. A wrong decode loses the guarantee.
        for t,right in ((a,False),(b,True)):
            rows=t.rows()
            hypot=sorted(Counter((r[3],r[4]) for r in rows if not r[1]).values())
            triple=sum(r[0]+r[1]+r[4]==0 for r in rows)
            require(hypot==([1,1,2,2] if right else [1,2,3]) and triple==1+right)
            for decoded in (hypot==[1,1,2,2],triple==2):
                selected="bcaadee" if decoded else "debbcae"
                require(certify(rows,selected)==Oracle(t).value(3).solved)


def check(k,n):
    a,b=lift(k,n)
    ca,cb,f=(5,4,3) if n==16 else (7,6,6)
    p=Oracle(a)
    q=Oracle(b)
    for depth in range(k+1):
        require(p.value(depth).solved==q.value(depth).solved)
    scale=2**(k-2)
    v=p.value(k+1).solved,q.value(k+1).solved
    require(v==(ca*scale,cb*scale))
    require(p.fixed(k+1)[0]==q.fixed(k+1)[0]==f*scale)
    r,s=a.rows(),b.rows()
    require(len(set(r))==len(set(s))==a.n)
    require(len(set(r)-set(s))==2**k)
    total=check_profiles(r,s,k)
    histories=0
    shares=tuple(range(4,a.m))
    for size in range(1,len(shares)):
        for subset in combinations(shares,size):
            def group(rows):
                g={}
                for row in rows:
                    g.setdefault(tuple(row[j] for j in subset),[]).append(row)
                return g
            ar,br=group(r),group(s)
            require(ar.keys()==br.keys())
            for y in ar:
                check_profiles(ar[y],br[y],k-size)
                histories+=1
    return dict(order=k,budget=k+1,seed_rows=n,rows=a.n,root_subsets=total,
                conditional_histories=histories,fixed=f*scale,left=v[0],right=v[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",type=int,choices=range(2,7),default=4)
    upper=parser.parse_args().through
    for n in (16,10):
        check_seed(n)
        for k in range(2,upper+1):
            print(json.dumps(check(k,n),sort_keys=True),flush=True)

if __name__=="__main__":
    main()
