"""Check the width theorem on every small width and every eligible curvature index."""
from __future__ import annotations

import argparse
import json

from probefork import LeafOracle, Table
from probefork.realize import construction, minimum_width, packed_seed
from .check_convex import profiles, require


def check(k, r, width=None):
    minimum=minimum_width(k,r)
    if width is None or width==minimum:
        width=minimum
        joint=construction("frontier",k,cell_size=r)
        a,b,c=(Table(joint.n,(*joint.columns[:-3],last)) for last in joint.columns[-3:])
        require(all(len({min(x,t.full^x) for x in t.columns}|{0})==width+1 for t in (a,b,c)),
                "redundant test at minimum width")
        require(c.blocks==Table(c.n,c.columns[:-1]).blocks and
                c.columns[-1].bit_count()==c.n//2,"bad resolution control")
    elif k==2:
        a,b=packed_seed(r,width-5)
    else:
        raise ValueError("wider-than-necessary test is implemented for order two only")
    require(a.columns[:-1]==b.columns[:-1] and a.n==b.n==(2**(k+1))*r,"old columns")
    require(a.m==b.m==width and len(a.blocks)==len(b.blocks)==a.n,"mis-sized instance")
    require(len(Table(a.n,a.columns[:-1]).blocks)<a.n,"no strict refinement")
    profiles(a,b,k)
    scale=2**(k-2)
    for kind,base,gap in [("miss",0,2*scale),("size",a.n*r,4*scale)]:
        for arm,t in enumerate((a,b)):
            opt=LeafOracle(t,kind,list_size=r)
            require(opt.solve(k+1)[0]==base+arm*gap and opt.fixed(k+1)[0]==base+gap,
                    f"bad {kind}, {k=} {width=} {r=}")
    # The boundary hinges survive, individually and as a sum.
    L=2**(width-k-1)
    edge=lambda n:max(0,n-1)+max(0,n-L+1)
    for t in (a,b):
        require(LeafOracle(t,edge).solve(k+1)[0]==a.n-2**(k+1),"edge hinges")
    return dict(k=k,m=width,r=r,capacity=L,rows=a.n,subsets=1<<width,
                fixed_miss=2*scale,adaptive_miss=[0,2*scale])


def suffixes(bits):
    """Independently enumerate every nonempty suffix set on a small cube."""
    n=1<<bits
    L=n//2
    gaps=set()
    possible={}
    cols=[sum(1<<i for i in range(n) if i>>j&1) for j in range(bits)]
    for mask in range(1,1<<n):
        size=mask.bit_count()
        x=max(min((c&mask).bit_count(),size-(c&mask).bit_count()) for c in cols)
        for r in range(1,L):
            loss=max(0,x-r)+max(0,size-x-r)
            ref=possible.setdefault((size,r),loss)
            if loss!=ref:
                gaps.add(r)
    require(gaps.isdisjoint({1,L-1}),"edge hinge gap")
    return dict(suffix_bits=bits,sets=(1<<n)-1,variable_hinges=sorted(gaps))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tags",type=int,default=3)
    p.add_argument("--through",type=int,default=4)
    p.add_argument("--size",type=int,default=10)
    args=p.parse_args()
    for bits in range(1,5):
        print(json.dumps(suffixes(bits)),flush=True)
    for tags in range(args.tags+1):
        for r in range(2,(4<<tags)-1):
            print(json.dumps(check(2,r,5+tags)),flush=True)
    for k in range(3,args.through+1):
        for r in range(2,args.size+1):
            print(json.dumps(check(k,r)),flush=True)


if __name__=="__main__":
    main()
