"""Check the convex-cost family independently on every subset and stopping time."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, product
import json

from probefork import LeafOracle, Oracle, Table
from probefork.realize import EXTRA, construction, seed


def require(x, message):
    if not x:
        raise ValueError(message)


def check_terms():
    """The four exact histograms used by the proof for arbitrarily many copies."""
    a,b=(t.rows() for t in seed("information"))
    c=[tuple(map(int,r)) for r in EXTRA]
    rows={}
    for tags in ((),(2,),(3,),(2,3)):
        def counts(source):
            return Counter((x[0],x[1],x[4]) for x in source if all(not x[j] for j in tags))
        left,right,common=map(counts,(a,b,c))
        triples=list(product((0,1),repeat=3))
        pos,neg=[],[]
        for t in triples:
            require(left[t]-right[t]==(-1)**(1+sum(t)), "not the advertised trade")
            group=pos if left[t]>right[t] else neg
            group.append((min(left[t],right[t]),common[t]))
        require(sorted(pos)==sorted(neg),"mismatched symbolic cells")
        rows[str(tags)]=sorted(pos)
    for mask in range(1,256):
        selected=[i for i in range(8) if mask>>i&1]
        counts=[sum(i>>j&1 for i in selected) for j in range(3)]
        if len(selected)!=4:
            require(any(abs(2*x-len(selected))<=1 for x in counts),"imbalanced final split")
    return rows


def profiles(t,u,k):
    """Direct construction of count dictionaries. No optimization or hashing of profiles."""
    for size in range(t.m+1):
        for js in combinations(range(t.m),size):
            def hist(table):
                cells=[0]*table.n
                for j in js:
                    c=table.columns[j]
                    for i in range(table.n):
                        cells[i]=2*cells[i]+(c>>i&1)
                return Counter(cells)
            a,b=hist(t),hist(u)
            require(sorted(a.values())==sorted(b.values()),"bad indexed profile")
            require(size>k or a==b,"bad labeled counts")


def check(k,r):
    menu=construction("information",k,cell_size=r)
    n=menu.n
    a,b=[Table(n,(*menu.columns[:-3],c)) for c in menu.columns[-3:-1]]
    require(len(a.blocks)==len(b.blocks)==n and n==r*(2**(k+1)), "wrong classes")
    require(a.m==k+3+(r-2).bit_length(), "wrong width")
    require(len(Table(n,a.columns[:-1]).blocks)<n,"no strict refinement")
    profiles(a,b,k)
    # Compare both fixed optimum and adaptive optimum to exact integer predictions.
    L=1<<(k+1)
    scale=1<<(k-2)
    payoffs={
        "entropy":(r**(r*L),((r-1)**(2*(r-1))*r**(4*r)*(r+1)**(2*(r+1)))**scale),
        "size":(L*r*r,L*r*r+4*scale),
        "miss":(0,2*scale)
    }
    for kind,(x,y) in payoffs.items():
        for table,expected in ((a,x),(b,y)):
            opt=LeafOracle(table,kind,list_size=r)
            require(opt.solve(k+1)[0]==expected and opt.fixed(k+1)[0]==y,
                    f"wrong {kind} at order {k}, size {r}")
    for table in (a,b):
        require(LeafOracle(table,"miss").solve(k+1)[0]==n-L and
                Oracle(table).best_guesses(k+1)==L,"wrong single guess bound")
    return dict(k=k,r=r,tests=a.m,rows=n,subsets=2**a.m,
                fixed_entropy_product=payoffs["entropy"][1],
                adaptive_entropy_product=payoffs["entropy"][0],list_gap=2*scale)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,default=4)
    p.add_argument("--size",type=int,default=8)
    args=p.parse_args()
    print(json.dumps(check_terms()),flush=True)
    for k,r in product(range(2,args.through+1),range(2,args.size+1)):
        print(json.dumps(check(k,r)),flush=True)


if __name__=="__main__":
    main()
