"""Independent support construction and simultaneous convex-cost checks."""
from collections import Counter
from functools import cache
from itertools import product
from json import loads
from pathlib import Path
from probefork import realize
if not __debug__:
    raise RuntimeError("These checks require assertions to be enabled.")


def unpack(rows):
    return [sum(x<<j for j,x in enumerate(row)) for row in rows]


# Exact transcription from theory.tex. Here e follows the tags and shares.
columns = [
    "0101100010110011","0011010001111111",
    "0000110000001111","0000001111111111",
    "1001100101010101","0110100101010101",
]
extra = "00000 01100 00011 01011 10010 11010 11001 10101".split()
assert all(c in Path("paper/theory.tex").read_text() for c in columns+extra)
bases = [set("".join(w) for w in zip(*columns[:4], e, strict=True)) for e in columns[4:]]
assert all(len(t)==16 for t in bases)


def insert_tag(word, tag):
    return word[:4]+tag+word[-1]


def supports(r,p,full_tags=None):
    """Build both arms from the printed columns with arbitrary full-tag choices."""
    L=4<<p
    assert 2<=r<=L-2
    cube = lambda n: ("".join(t) for t in product("01",repeat=n))
    if r%4==1:
        return [set(cube(5+p))-rows for rows in supports(L-r,p,full_tags)]
    u=2+(r-2)%4
    z,o="0"*p,"1"*p
    common=set()
    if u==3:
        common={insert_tag(w,o) for w in extra}
    if u==4:
        for a,b,e in cube(3):
            common.add(a+b+"00"+o+e)
            common.add(a+b+"11"+b*p+e)
    if full_tags is None:
        full_tags=range(1,1+(r-u)//4)
    for tag in full_tags:
        common.update(insert_tag(w,f"{tag:0{p}b}"[::-1]) for w in cube(5))
    assert len(common)==8*(r-2)
    arms=[{insert_tag(w,z) for w in rows}|common for rows in bases]
    assert all(len(rows)==8*r for rows in arms)
    return arms


def lift(arms,k):
    return [{w[:-1]+"".join(bits)+str((int(w[-1])+bits.count("1"))%2)
             for w in arm for bits in product("01",repeat=k-2)} for arm in arms]


def tables():
    # Independently reconstitute both tables of small counts from the paper.
    for selected,expected in [
        ([], [(1,1)]*2+[(2,1)]*2),
        ([2],[(0,0)]+[(1,1)]*3),
        ([3],[(0,0)]*2+[(0,1),(1,1)]),
        ([2,3],[(0,0)]*3+[(0,1)]),
    ]:
        buckets=[[],[]]
        for a,b,e in product("01",repeat=3):
            def counts(t):
                return sum(w[0]+w[1]+w[-1]==a+b+e and all(w[i]=="0" for i in selected)
                           for w in t)
            h=min(map(counts,bases))
            g=counts(extra)
            buckets[(a+b+e).count("1")%2].append((h,g))
            if b=="0" and not selected:
                assert h==1
        assert all(sorted(b)==expected for b in buckets)
    expect=[
        ((10,6,10,0),(5,3,5,0),(3,1,3,0)),
        ((14,8,14,8),(7,4,7,4),(4,1,5,2)),
        ((18,14,18,12),(9,7,9,6),(5,3,5,3)),
    ]
    for r,reference in enumerate(expect,2):
        _,b=supports(r,1)
        for stage,cells in enumerate([[b],
                  [[w for w in b if w[i]==x] for x in "01" for i in (0,-1)],
                  [[w for w in b if w[0]==x and w[-1]!=x] for x in "01"]]):
            for cell in cells:
                assert tuple(sum(w[j]=="1" for w in cell) for j in range(1,5))==reference[stage]
    assert sum(n==2 for n in Counter(w[:4] for w in bases[0]).values())==4


def proof_trees(words,r,k):
    # Read all unmasked shares, a, and masked e. In A finish according to a=e.
    # A single leaf profile then attains the minima for every hinge simultaneously.
    adaptive=Counter()
    fixed=Counter()
    for w in words:
        z=w[-k+1:-1]
        e=str((int(w[-1])+z.count("1"))%2)
        fixed[z,w[0],e,w[1]]+=1
        adaptive[z,w[0],e,w[2] if w[0]==e else w[1]]+=1
    expected=sorted(([r-1,r-1]+[r]*4+[r+1,r+1])*(1<<(k-2)))
    assert sorted(fixed.values())==expected
    return sorted(adaptive.values())==[r]*(1<<(k+1))


def hinge_minima(rows,m,k,L):
    """Direct tree recurrence for every h=1,...,L-1, with no balancing assumptions."""
    depth=k+1
    cols=[sum(((w>>i)&1)<<j for j,w in enumerate(rows)) for i in range(m)]
    hs=range(1,L)
    @cache
    def solve(live,left):
        if left.bit_count()==m-depth:
            return tuple(max(0,live.bit_count()-h) for h in hs)
        options=[action(live,left,i) for i in range(m) if left>>i&1]
        return tuple(map(min,zip(*options)))
    def action(live,left,i):
        child=left^(1<<i)
        a,b=solve(live&cols[i],child),solve(live&~cols[i],child)
        return tuple(x+y for x,y in zip(a,b))
    forced=[action((1<<len(rows))-1,(1<<m)-1,i) for i in range(m)]
    return tuple(map(min,zip(*forced))), [(s[0],s[-1]) for s in forced]

def verify(k,r,p,full_tags=None):
    L=4<<p
    m=k+3+p
    N=(1<<(k+1))*r
    arms=lift(supports(r,p,full_tags),k)
    assert all(len(t)==N for t in arms)
    assert proof_trees(arms[0],r,k)
    assert not proof_trees(arms[1],r,k)
    a,b=(unpack([map(int,w) for w in words]) for words in arms)
    # Confirm the released implementation and this independently built pair
    # agree as supports after aligning columns, without importing project solvers.
    if full_tags is None:
        assert realize.minimum_width(k,r)==k+1+(r+1).bit_length()
        if k==2:
            models=realize.packed_seed(r,p)
            produced=[t.rows() for t in models]
        else:
            joint=realize.construction("frontier",k,cell_size=r)
            produced=[[w[:-3]+(w[j],) for w in joint.rows()] for j in [-3,-2]]
        assert [w[:-1] for w in produced[0]]==[w[:-1] for w in produced[1]]
        assert [set(unpack(rows)) for rows in produced]==[set(a),set(b)]
    old=(1<<(m-1))-1
    assert len({x&old for x in a})<N
    batch=[N]*(L-1)
    for mask in range(1<<m):
        ca,cb=(Counter(x&mask for x in t) for t in (a,b))
        if mask.bit_count()<=k or mask==old:
            assert ca==cb
        assert sorted(ca.values())==sorted(cb.values())
        if mask.bit_count()==k+1:
            batch=[min(prev,sum(max(0,v-h) for v in ca.values())) for h,prev in enumerate(batch,1)]
    scale=1<<(k-2)
    expected_a=tuple((1<<(k+1))*max(0,r-h) for h in range(1,L))
    expected_b=tuple(v+2*scale*(h==r) for h,v in enumerate(expected_a,1))
    best_a,edges_a=hinge_minima(a,m,k,L)
    best_b,edges_b=hinge_minima(b,m,k,L)
    assert edges_a==edges_b
    assert expected_a==best_a and expected_b==best_b==tuple(batch)
    return dict(k=k,m=m,r=r,capacity=L,rows=N,subsets=1<<m,
                fixed_miss=batch[r-1],adaptive_miss=[best_a[r-1],best_b[r-1]])


def suffix(bits):
    """Enumerate every suffix set, including the empty set, with both endpoint counts."""
    n=1<<bits
    L=n//2
    optimal={}
    cols=[sum(1<<w for w in range(n) if w>>j&1) for j in range(bits)]
    for live in range(1<<n):
        s=live.bit_count()
        splits=[((live&col).bit_count(),(live&~col).bit_count()) for col in cols]
        desired=(max(0,2-s),max(0,s-2*L+2))
        assert desired in [(int(x==0)+int(y==0),int(x==L)+int(y==L)) for x,y in splits]
        for h in range(1,L):
            v=min(max(0,x-h)+max(0,y-h) for x,y in splits)
            optimal.setdefault((h,s),set()).add(v)
    variable=sorted({h for (h,s),values in optimal.items() if len(values)>1})
    assert variable==list(range(2,L-1))
    return dict(suffix_bits=bits,sets=(1<<n)-1,variable_hinges=variable)

def check_placement():
    # Cases with nonconsecutive full tags, including a complement and
    # a base size two that can use the all-ones tag. Test at extra width.
    cases=[(3,10,(5,7)),(3,11,(1,6)),(3,12,(2,5)),(3,21,(3,4)),(4,23,(2,5,7,10,13))]
    for p,r,tags in cases:
        verify(2,r,p,tags)
    print("Alternative tag placements",len(cases))


if __name__=="__main__":
    tables()
    records=[loads(line) for line in Path("results/audit/frontier.jsonl").read_text().splitlines()]
    for i,record in enumerate(records):
        if "suffix_bits" in record:
            assert suffix(record["suffix_bits"])==record
        else:
            k=record["k"]
            assert verify(k,record["r"],record["m"]-k-3)==record
        if (i+1)%10==0 or i==3:
            print("records verified",i+1,flush=True)
    print("records | nonempty suffixes | pairs | subsets | hinges")
    print(len(records),sum(x.get("sets",0) for x in records),len(records)-4,
          sum(x.get("subsets",0) for x in records),sum(x.get("capacity",1)-1 for x in records))
    check_placement()
