"""Check all one-error response words on the matched tolerance family."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json

from probefork import Oracle, Table
from probefork.robust import ErrorOracle
from probefork.tolerance import coverage, laboratory, tolerant_pair
from .check_convex import profiles, require


def words(table):
    return [sum(x<<i for i,x in enumerate(w)) for w in table.rows()]


def unique_words(table):
    """All transcripts after omitting each possible test. Check each corrupted record too."""
    records=words(table)
    counts=[]
    for omitted in range(table.m):
        tested=((1<<table.m)-1)^(1<<omitted)
        observed=Counter(w&tested for w in records)
        # Flip at most one *purchased* bit. All full words are distinct.
        counts.append([0,0])
        for prefix in range(1<<(table.m-1)):
            low=(1<<omitted)-1
            y=(prefix&low)|((prefix&~low)<<1)
            live=observed[y]+sum(observed[y^(1<<j)] for j in range(table.m) if j!=omitted)
            if live==1:
                counts[-1][int(not observed[y])]+=1
    return counts


def check(k):
    info=coverage(k)
    a,b=tolerant_pair(k)
    q=info.budget
    common=a.columns[:-1]
    require(a.n==b.n==info.rows and a.m==b.m==q+1,"incorrect dimensions")
    require(common==b.columns[:-1],"unaligned old menu")
    require(len(a.blocks)==len(b.blocks)==a.n and len(Table(a.n,common).blocks)<a.n,
            "no strict refinement")
    joint=laboratory(k)
    control=Table(a.n,(*common,joint.columns[-1]))
    require(control.blocks==Table(a.n,common).blocks and
            joint.columns[-1].bit_count()==a.columns[-1].bit_count(),"invalid control")
    # For larger k, checking the m-1 dimensional projections with labels except
    # the one omitting the flag suffices for all their subprojections.
    masks=[((1<<a.m)-1)^(1<<j) for j in range(a.m)]
    for j,mask in enumerate(masks):
        u,v=[Counter(w&mask for w in words(t)) for t in (a,b)]
        require(sorted(u.values())==sorted(v.values()) and (j==k or u==v),"projection")
    if k<=7:
        profiles(a,b,k)
    left,right=unique_words(a),unique_words(b)
    require(not any(map(sum,right)) and sum(map(sum,left))==info.clean and
            left[k]==[info.clean,0],"unexpected certifiable observations")
    expected=[info.weighted(),Fraction(0)]
    result=dict(k=k,rows=a.n,tests=a.m,clean=info.clean,
                match_all_subsets_direct=k<=7,records_checked=2*a.m*(1<<q),
                unique_left=left,unique_right=right,rate=str(info.rate),weighted=str(expected[0]))
    if k<=6:
        scores=[]
        for t,p in zip((a,b),expected,strict=True):
            solver=ErrorOracle(t)
            require(solver.probability(q)==p,"incorrect adaptive bound")
            if k<=4:
                plain,classes=solver.expanded()
                literal=Oracle(plain,classes)
                require(literal.value(q)==solver.solve(q)[0],"explicit worlds")
            scores.append(Oracle(t).value(q).solved)
        require(scores[0]==scores[1],"noiseless gap")
        result.update(noiseless=scores[0],expanded=k<=4,dynamic_program=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,default=12)
    args=p.parse_args()
    for k in range(3,args.through+1):
        print(json.dumps(check(k)),flush=True)
    for power in range(4,13):
        q=1<<power
        info=coverage(q-1)
        require(info.rate<=Fraction(q-1,q+3),"upper bound")
        print(json.dumps(dict(exact_formula_only=True,k=q-1,group_length=info.length,
                rate=float(info.rate),weighted=float(info.weighted()),
                scaled_deficit=float(q*(1-info.rate)))),flush=True)


if __name__=="__main__":
    main()
