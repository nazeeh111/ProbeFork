"""Review the additional common-group construction given by the lead."""
from collections import Counter
from functools import cache
from itertools import combinations
from math import prod
from pathlib import Path
import re
import runpy

V = runpy.run_path(str(Path(__file__).resolve().with_name("verify.py")))
check, distribution, matched = V["check"], V["distribution"], V["matched"]
cols = re.findall(r"`([01]{16})`", V["source"]("information.md"))
base = tuple(V["columns_to_rows"](cols[:4]+[e]) for e in cols[4:])
C = tuple(int(w[::-1], 2) for w in "00000 01100 00011 01011 10010 11010 11001 10101".split())
a,b,c,d,e = 1,2,4,8,16
abe = a|b|e


def coefficients():
    # The only affected stratum sets the observed c,d and all observed tags
    # to zero. Verify identical (common intercept, common slope) multisets
    # for the projections receiving the A and B excesses, before choosing r.
    check(set(distribution(C,abe).values())=={1} and len(distribution(C,abe))==8, "C fixed")
    for extra in (0,c,d,c+d):
        mask=abe|extra
        x,y,z = (distribution(rows,mask) for rows in (*base,C))
        halves = {-1:Counter(), 1:Counter()}
        for answer in range(32):
            if answer & ~mask:
                continue
            diff = x[answer]-y[answer]
            if answer & extra:
                check(diff == 0, "residual unaffected")
                continue
            check(diff == (1 if answer.bit_count()%2 else -1), ("parity", mask, answer))
            halves[diff][min(x[answer], y[answer]),z[answer]]+=1
        check(halves[1]==halves[-1], ("parity classes", extra, halves))
        print("conditional c,d mask", extra, "matching (common base, copy count) multiset", sorted(halves[1].items()))

    def offsets(branch, answer):
        group = [tuple(x for x in rows if x&branch == answer) for rows in (base[1],C)]
        return {bit: tuple(sum(bool(x&bit) for x in rows)-len(rows)//2 for rows in group)
                for bit in (a,b,c,d,e) if not bit & branch}

    check(offsets(0,0) == {a:(0,0), b:(2,0), c:(-2,-2), d:(2,0), e:(0,0)}, "root balance")
    for root, other in ((a,e),(e,a)):
        for ans in (0,root):
            got=offsets(root,ans)
            check(got == {other:(0,0), b:(1,0), c:(-1,-1), d:(1,0)}, ("child",root,ans,got))
    for ans in (a,e):
        check(offsets(a|e,ans)=={b:(1,0),c:(-1,-1),d:(1,1)}, ("B off-diagonal",ans))
    for ans in (0,a,e,a|e):
        for arm in (base[0],C):
            part = tuple(x for x in arm if x&(a|e)==ans)
            last = c if ans in (0,a|e) else b
            check(2*sum(bool(x&last) for x in part) == len(part), "A balance")
    for arm in base:
        check(sorted(distribution(arm,abe).values()) == [1,1,2,2,2,2,3,3], "base fixed")
    print("all B root, child and off-diagonal imbalance intercepts and slopes verified")
    print("A balanced splits and fixed subset counts verified separately on base and each copy")


def instance(r,k):
    tags=(r-2).bit_length()
    old=4+tags
    pair=[]
    for original in base:
        grouped=tuple((x&15) | (j<<4) | ((x>>4)<<old)
                      for j in range(r-1) for x in (original if j==0 else C))
        pair.append(grouped)
    return V["expand"](pair, old, k-2), k+3+tags


def combined(parts):
    hinge, square, entropy, occupied=zip(*parts)
    return sum(hinge),sum(square),prod(entropy),sum(occupied)


def best(parts):
    return tuple(map(min,zip(*parts)))


def analyze(rows,r,m,k):
    # Four independent minima. The last objective F(s)=(s-1)_+ is affine
    # on the positive integers. The first F(s)=(s-r)_+ isolates one bend.
    def leaf(n):
        return max(0,n-r), n*n, n**n, max(0,n-1)
    cols=tuple(sum(1<<i for i,x in enumerate(rows) if (x>>j)&1) for j in range(m))

    @cache
    def solve(possible,tested):
        if tested.bit_count()==k+1 or not possible:
            return leaf(possible.bit_count())
        result=[]
        for j,col in enumerate(cols):
            if not (tested>>j)&1:
                next_mask=tested | (1<<j)
                result.append(combined((solve(possible&col,next_mask),solve(possible&~col,next_mask))))
        return best(result)

    adaptive = solve((1<<len(rows))-1,0)
    fixed=best(combined(leaf(n) for n in distribution(rows,sum(1<<j for j in tests)).values())
               for tests in combinations(range(m),k+1))
    scale=1<<(k-2)
    optimum=combined([leaf(r)]*(8*scale))
    fallback=combined([leaf(r-1),leaf(r+1),leaf(r),leaf(r)]*(2*scale))
    solve.cache_clear()
    check(fixed==fallback, ("fixed",r,k,fixed,fallback))
    return adaptive==optimum,adaptive==fallback


def test(r,k):
    pair,m=instance(r,k)
    matched(pair,m,k)
    check(len(pair[0])==8*r*(1<<(k-2)),("n",r,k))
    check(analyze(pair[0],r,m,k)==(True,False),("A",r,k))
    check(analyze(pair[1],r,m,k)==(False,True),("B",r,k))
    print("direct law, profiles, refinement, adaptive and fixed optima verified", "r",r,"k",k,"m",m)


def narrow_width():
    census=Counter()
    for support in range(1<<8):
        rows=[x for x in range(8) if (support>>x)&1]
        total=len(rows)
        score=max(min(sum(bool(x&t) for x in rows),sum(not(x&t) for x in rows)) for t in (1,2,4))
        census[(total,score)]+=1
        check(score==total//2 or (total==4 and score==1), ("cube balance", support))
    check(census[(4,1)]==8, "four-point exceptions")
    print("all 256 three-bit suffix supports checked, eight unbalanced four-point exceptions")


def single_guess():
    # The optional menus in docs/minimum.md at k=2 have equal optimal MAP
    # coverage across arms but improve on every fixed batch within each arm.
    pair=[]
    for config in (0,1):
        rows=[]
        for y in range(4):
            bit=(y.bit_count()%2)^config
            rows.extend(((y<<2)|2,(y<<2)|3*bit))
        pair.append(tuple(sorted(rows,key=lambda x:x&7)))
        leaves=set()
        for x in rows:
            y=x>>2
            bit=(y.bit_count()%2)^config
            leaves.add((y,(x>>(1-bit))&1))
        sizes=[len(distribution(rows,15^bit)) for bit in (1,2,4,8)]
        check(len(leaves)==8 and sizes==[6]*4, ("MAP",leaves,sizes))
    matched(pair,4,2)
    print("single guesses in the optional k=2 pair, adaptive 8/8 and fixed 6/8 in each arm")


if __name__=="__main__":
    narrow_width()
    single_guess()
    coefficients()
    for r in (2,3,4,5,6,7,8,9,10,11,16,17,18,23,32,33,34):
        test(r,2)
    for r in (2,3,4,5,6,7,9,10):
        test(r,3)
    for r in (2,4,6,10):
        test(r,4)
    for r in (3,6):
        test(r,5)
