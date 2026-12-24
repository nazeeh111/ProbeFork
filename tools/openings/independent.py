"""Build the published families from set membership rules, then check them.

The packet's generator is imported only to compare its supports and scores
against the independently reconstructed cases. The solver uses forced.cpp.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path
from random import Random
from subprocess import run
import sys

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from probefork import openings as published_cases
scratch=root/"work"/"opening-check"

def odd(x): return x.bit_count()%2
def solve(q,arms,match=True):
    n=len(arms[0])
    values=[q-1,0 if match else -1,n,*arms[0],*arms[1]]
    line=' '.join(map(str,values))+'\n'
    out=run([scratch/'forced'],input=line,text=True,stdout=-1,check=True).stdout
    i,j,f,*both=map(int,out.split())
    assert (i,j,len(both))==(q-1,n,2*(q+2))
    return f,both[:q+2],both[q+2:],out

def pair(q,background):
    return tuple(sorted(background+[x for x in range(1<<q) if odd(x)==t]) for t in (0,1))

def local_checks():
    count=0
    for d in range(1,11):
        for triple in (False,True):
            for missing in (False,True):
                center=[1,2,3] if triple else [1,3]
                background=[c<<d for c in center]
                background+=[(3<<d)+(1<<j) for j in range(int(missing),d)]
                f,a,b,_=solve(d,pair(d,background),False)
                expected=(((3,3),(2,2)),((4,5),(4,3)))[triple][missing]
                assert (min(a),min(b))==expected,(d,triple,missing,a,b)
                count+=1
    for r in range(10):
        for center in (0,1) if r else (0,):
            q=r+2
            c=common(q,{center},{})
            f,a,b,_=solve(q,pair(q,c),False)
            assert a[:2]==[7,6] and b[:2]==[6,7],(r,center,a,b)
            assert min(a[-2:]+b[-2:])>=7
            assert min(a+b)==6 and min(a)==min(b)
            count+=1
    print('local loss tables and translated cores checked',count,flush=True)

def small(k):
    old,order={
        2:((3292963369,3293159974),(0,1,4,2,3)),
        3:((6829711367870825,6829518094342550),(0,2,1,5,3,4)),
    }[k]
    def transformed(code):
        words=[]
        while code:
            w=(code&-code).bit_length()-1
            words.append(sum(1<<i for i,j in enumerate(order) if w&(1<<j)))
            code&=code-1
        return sorted(words)
    return tuple(map(transformed,old))

def split(z,r,side):
    lens=(r//2,r-r//2)
    low=z&((1<<lens[0])-1)
    high=z>>lens[0]
    values=(low,high)
    return values[side],values[1-side],lens[1-side]

def layout(k,version):
    r=k-1
    if k<=6:
        other,edges={
            4:(7,[(0,2,2),(1,2,2)]),
            5:(13,[(0,3,2),(0,2,3),(1,4,0),(1,8,1)]),
            6:(31,[(0,1,2),(0,2,3),(0,9,4),(1,4,0),(1,8,1)])
        }[k]
        return {0,other},{(beta,z^b):j for beta,z,j in edges for b in (0,1<<j)},None
    h=1
    while 2**h<r+1: h+=1
    forced=[1<<i for i in range(h)]+[3]
    rest=sorted(set(range(1,2**h))-set(forced))
    rng=Random(version)
    if version!=0: rng.shuffle(rest)
    labels=(forced+rest)[:r-2]
    order=[list(range(1<<(s-2))) for s in (r//2,r-r//2)]
    if k==7 and version:
        # Four choices of position outside the unique odd dependency.
        labels=[1,2,3]
        labels.insert((version-1)//4,4)
        for side in (0,1):
            if (version-1)&(1<<side): order[side].reverse()
    elif version:
        rng.shuffle(labels)
        for seq in order: rng.shuffle(seq)
    free=[j for j in range(r) if j not in {0,r//2}]
    assert len(free)==len(labels)
    guards=1+(1<<(r//2))
    # Compute the acceptance equations separately, one label bit per equation.
    checks=[sum(1<<a for a,b in zip(free,labels) if b&(1<<j)) for j in range(h)]
    centers={z for z in range(1<<r) if z&guards==guards and not any(odd(z&u) for u in checks)}
    extra={}
    directions={}
    for z in range(1<<r):
        for side in (0,1):
            tag,body,s=split(z,r,side)
            if tag%2 or odd(tag): continue
            # With bit 0 fixed and parity known, the upper p-2 bits give the rank.
            i=order[side][tag>>2]
            j0,j1,selector=[(2*i+o)%s for o in range(3)]
            directions[side,tag]=(j0,j1,selector)
            j=(j0,j1)[(body>>selector)&1]
            if not odd(body&~((1<<selector)|(1<<j))):
                extra[side,z]=j+(0 if side else r//2)
    return centers,extra,directions

def common(q,centers,extra):
    r=q-2
    out=[]
    for z in range(1<<r):
        nearby=any((z^(1<<j)) in centers for j in range(r))
        for xy in range(4):
            flags=[]
            if z in centers:
                if xy==3:
                    flags=[3]
                elif xy:
                    flags=[1,3]
                    if (xy==2)==bool(odd(z)): flags.append(2)
            if nearby and xy in (1,2):
                assert not flags
                flags=[3]
            if xy in (0,3) and (xy//3,z) in extra:
                assert not flags
                flags=[1,2]
            out.extend((z<<2)+xy+(c<<q) for c in flags)
    assert len(out)==len(set(out))
    return out

def check_graph(k,centers,extra):
    r=k-1
    C=len(centers)
    E=len(extra)//2
    assert C==2**(r-2-r.bit_length()) and E==2**(r-3)
    assert len(centers)==2*sum(map(odd,centers))
    ball={w^u for w in centers for u in [0]+[1<<i for i in range(r)]}
    assert len(ball)==C*(r+1)
    assert not any(z in centers for side,z in extra)
    sites=set(extra)
    seen=set()
    lost=Counter()
    designated=Counter()
    for side,z in sites:
        j=extra[side,z]
        a=(side,z^(1<<j))
        assert a in sites and extra[a]==j
        if not (z>>j)&1: designated[j]+=1
        if (side,z) in seen: continue
        graph={}
        todo={(side,z)}
        while todo:
            v=todo.pop()
            seen.add(v)
            graph[v]={j:(side,v[1]^(1<<j)) for j in range(r) if (side,v[1]^(1<<j)) in sites}
            todo.update(set(graph[v].values())-seen)
        assert len(graph)==4
        # Count matchings directly. Deleting all edges in a given physical
        # direction models forcing that bit before any flag is observed.
        edges=[(a,b,j) for a in graph for j,b in graph[a].items() if a<b]
        assert len(edges)==3
        def matching(cut):
            remaining=[(a,b) for a,b,j in edges if j!=cut]
            pairs=sum(len({a,b,c,d})==4 for a,b in remaining for c,d in remaining)//2
            return (2 if pairs else int(bool(remaining))),pairs
        assert matching(None)==(2,1)
        for j in {j for _,_,j in edges}: lost[j]+=2-matching(j)[0]
    assert seen==sites and lost==designated
    assert len(lost)==r and min(lost.values())>=C//2
    return [lost[j] for j in range(r)]

def groups(words,key):
    buckets=defaultdict(list)
    for w in words: buckets[key(w)].append(w)
    return buckets

def loss(words,mask):
    sizes=Counter(x&mask for x in words)
    return sum(n for n in sizes.values() if n>=2)

def replay(k,directions,words,root):
    # Choose tests on buckets of equal responses. No lookup of the row's
    # true identity is available to the action rule.
    q=k+1
    r=k-1
    zmask=(1<<r)-1
    def z(w): return (w>>2)&zmask
    bill=0
    triples=0
    for side,after_root in groups(words,lambda w:(w>>root)&1).items():
        for tag,block in groups(after_root,lambda w:split(z(w),r,side)[0]).items():
            def payload(w): return split(z(w),r,side)[1]
            s=split(0,r,side)[2]
            p=r-s
            if (side,tag) not in directions:
                assert 1+p+s+1==q
                for bucket in groups(block,payload).values():
                    bill+=min(loss(bucket,1<<i) for i in (1-root,q,q+1))
                continue
            j0,j1,sig=directions[side,tag]
            assert 1+p+2+(s-1)==q
            for (u,other),bucket in groups(block,lambda w:((w>>q)&1,(w>>(1-root))&1)).items():
                if u and other!=side:
                    assert len({payload(w)&((1<<(s-1))-1) for w in bucket})==len(bucket)
                    continue
                for ell,tail in groups(bucket,lambda w:(payload(w)>>sig)&1).items():
                    d=(j0,j1)[ell]
                    omit=max(set(range(s))-{sig,d}) if u else d
                    sizes=Counter(payload(w)&~(1<<omit) for w in tail)
                    assert all(n==1 or (not u and other==side and n==3) for n in sizes.values())
                    triples+=sum(n==3 for n in sizes.values())
                    bill+=sum(n for n in sizes.values() if n>1)
    assert triples==1<<(r-3)
    return bill

def check(k,version=0,exact=True):
    q=k+1
    r=k-1
    if k<4:
        arms=small(k)
    else:
        centers,extra,directions=layout(k,version)
        H=common(q,centers,extra)
        arms=pair(q,H)
    n=len(arms[0])
    assert len(set(arms[0]))==len(set(arms[1]))==len(arms[1])==n
    old=[Counter(w>>1 for w in rows) for rows in arms]
    assert old[0]==old[1] and max(old[0].values())==2
    if not version:
        published=published_cases.pair(k)
        assert all(a==sorted(p) for a,p in zip(arms,published))
        assert all((a^b)<=1 for a,b in zip(*published))
    if k>=7:
        C=len(centers)
        E=len(extra)//2
        cut=check_graph(k,centers,extra)
        assert n==2**k+(2*r+6)*C+4*E
        # The distribution of complete nonzero flag sets by site parity
        # suffices to verify every profile once all regular probes are read.
        sites=groups(H,lambda w:w&((1<<q)-1))
        counts=[Counter(tuple(sorted(y>>q for y in rows)) for x,rows in sites.items()
                        if odd(x)==t) for t in (0,1)]
        assert counts[0]==counts[1]
        best=6*C+3*E
        for t,rows in enumerate(arms):
            for root in (0,1):
                assert replay(k,directions,rows,root)==best+(root==t)*C
        assert published_cases.scores(k)==(n,best,C)
        assert published_cases.regret(k)==Fraction(1,20*2**r.bit_length()+4*r+12)
    if exact:
        f,a,b,out=solve(q,arms)
        optimum=min(a)
        assert min(b)==optimum<f
        assert [j for j,x in enumerate(a) if x==optimum]==[1]
        assert [j for j,x in enumerate(b) if x==optimum]==[0]
        penalty=min(x+y for x,y in zip(a,b))-2*optimum
        assert a[0]-optimum==b[1]-optimum==penalty
        assert Fraction(1,44*k)<=Fraction(penalty,2*n)<=Fraction(2,k+3)
        assert published_cases.scores(k)==(n,optimum,penalty)
        if k>=7:
            assert penalty==C and optimum==best
            for v in (a,b):
                assert min(v[-2:])>=best+C
                assert all(g>=best+p for g,p in zip(v[2:-2],cut,strict=True))
        if not version: print(out,end='',file=log,flush=True)
    if k>=7 and k<=10 and version:
        return frozenset(H)
    print('order',k,'N',n,'forced optimization' if exact else 'construction replay',flush=True)

if __name__=='__main__':
    local_checks()
    with (scratch/'independent.txt').open('w') as log:
        for k in range(2,18): check(k,exact=k<=14)
        for k,variants in ((7,16),(8,8),(9,4),(10,4)):
            tested={check(k,version=v+1) for v in range(variants)}
            print('order',k,'valid alternative layouts',len(tested),flush=True)
            if k==7: assert len(tested)==16
    replay=[line.split() for line in (scratch/'independent.txt').read_text().splitlines()]
    assert replay==[line.split() for line in (here/'independent.txt').read_text().splitlines()]
    assert replay[:11]==[line.split() for line in (here/'direct.txt').read_text().splitlines()]
    print('Independent checks passed',flush=True)
