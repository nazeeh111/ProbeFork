"""Independent clean and single-flip worlds at every published order."""
from collections import Counter
from fractions import Fraction
from functools import cache, reduce
from math import comb
from operator import xor
from probefork import tolerance
if not __debug__:
    raise RuntimeError("These checks require assertions to be enabled.")


def unpack(rows):
    return [sum(x<<j for j,x in enumerate(row)) for row in rows]



def normal(q):
    d = q.bit_length()-1
    R = 1 << (q-1)
    labels = [i for i in range(1 << d) if i.bit_count() > 1]
    labels += [0]*(q-(1<<d)) + [1<<j for j in range(d)] + [0]
    odd = {w for w in range(2*R) if w.bit_count()%2}
    even = set(range(2*R))-odd
    e = {x for x in even if reduce(xor, (c for i,c in enumerate(labels) if x>>i&1),0)==0}
    h = max((k for k in range(1,q,2) if d*k<=q-d-1),default=1)
    o = {x for x in odd if all(sum(x>>j&1 for j in range(i*h,(i+1)*h))<h/2 for i in range(d))}
    assert len(o)==len(e)==R//(1<<d)
    assert 0 in e and R in o
    def shadow(xs):
        return {x^(1<<i) for x in xs for i in range(q)}
    assert shadow(e)==odd
    near=shadow(o)
    if q>4:
        assert len(near)==len(o)*(1+d*Fraction(comb(h,(h+1)//2),1<<(h-1)))
        assert len(e&near)*(1<<d)==len(near)
    return (even,odd),e|o,even-(near|e)


def check_arm(active,common,success,q):
    M=q+1
    f=1<<q
    words=sorted(active|{f|x for x in common})
    # For every full reading y store all source rows and the number of
    # explicit worlds landing there. Projection unions deduplicate rows.
    live=[0]*(1<<M)
    counts=[0]*(1<<M)
    for i,row in enumerate(words):
        for error in [0]+[1<<j for j in range(M)]:
            live[row^error]|=1<<i
            counts[row^error]+=1
    assert sum(counts)==len(words)*(M+1)
    for j in range(M):
        observed=[]
        for w in range(1<<M):
            if w>>j&1:
                continue
            u=w|(1<<j)
            ids=live[w]|live[u]
            if ids.bit_count()==1:
                row=words[ids.bit_length()-1]
                assert row==w and counts[w]==counts[u]==1 and j==q
                observed.append(w)
        assert set(observed)==(success if j==q else set())
    return words,live,counts


def forced(words,live,counts,q,robust):
    M=q+1
    @cache
    def score(y,remaining):
        if remaining.bit_count()==1:
            u=y|remaining
            if robust:
                return (counts[y]+counts[u]) * ((live[y]|live[u]).bit_count()==1)
            return int((y in support)+(u in support)==1)
        return max(split(y,remaining,1<<j) for j in range(M) if remaining>>j&1)
    def split(y,remaining,x):
        return score(y,remaining^x)+score(y|x,remaining^x)
    support=set(words)
    return [split(0,(1<<M)-1,1<<j) for j in range(M)]


def check(q):
    M=q+1
    (ev,od),common,success=normal(q)
    a,b=tolerance.tolerant_pair(q-1)
    assert a.columns[:-1]==b.columns[:-1]
    def restore(t):
        return set(unpack(w[:-2]+(w[-1],w[-2]) for w in t.rows()))
    information=tolerance.coverage(q-1)
    assert a.n==b.n==information.rows==len(ev)+len(common)
    assert information.clean==len(success)
    for eps in (Fraction(0), Fraction(1,10), Fraction(1)):
        assert information.weighted(eps)==Fraction(len(success),a.n)*(1-eps+eps/M)
    forced_counts=[]
    for t,side,approved in [(a,ev,success),(b,od,set())]:
        words,live,counts=check_arm(side,common,approved,q)
        assert set(words)==restore(t)
        if q<=8:
            force=forced(words,live,counts,q,True)
            assert force==[2*len(approved)]*q+[0]
            forced_counts.append(forced(words,live,counts,q,False))
    if forced_counts:
        assert forced_counts[0]==forced_counts[1]
    l,r=restore(a),restore(b)
    # All subprojections lie in a matched labeled projection unless they contain all x.
    for j in range(M):
        al,br=(Counter(w&~(1<<j) for w in t) for t in [l,r])
        assert sorted(al.values())==sorted(br.values())
        assert j==q or al==br
    assert len({w&~(1<<(q-1)) for w in l})<a.n
    print(q,a.n,len(success),2*M*(1<<q),2*(M+1)*a.n,forced_counts[:1],flush=True)
    return 2*M*(1<<q),2*(M+1)*a.n

def majority(q, B=None):
    # Include arbitrary signs, non-power-of-two counts and a partial final class.
    R=1<<(q-1)
    B=B or (q*q-1).bit_length()
    h=max(i for i in range(1,q,2) if B*i<=q-1)
    u=R>>B
    classes=[[] for _ in range(1<<B)]
    for prefix in range(R):
        pattern=sum((((prefix>>(j*h))&((1<<h)-1)).bit_count()>h//2)<<j for j in range(B))
        classes[pattern].append(prefix|((1-prefix.bit_count()%2)*R))
    gamma=u*(1+B*Fraction(comb(h,(h+1)//2),1<<(h-1)))
    for words in classes:
        assert len(words)==u
        assert len({x^(1<<i) for x in words for i in range(q)})==gamma
    for t in [(R+q-1)//q,(R+q-1)//q+1, R//3]:
        s=sum(classes[:(t+u-1)//u],[])[:t]
        assert len(set(s))==t and R in s
        assert len({x^(1<<i) for x in s for i in range(q)}) <= ((t+u-1)//u)*gamma
    return len(classes)


if __name__ == "__main__":
    print("q | rows per arm | unique clean A | records | worlds | noiseless forced counts")
    print("totals",list(map(sum,zip(*(check(q) for q in range(4,14))))))
    print("generalized classes",sum(majority(q) for q in range(7,15)))
    print("additional classes with h>1",sum(majority(q,b) for q,b in [(7,2),(10,3),(11,2),(14,3)]))
    for q in [1<<j for j in range(4,13)]:
        info=tolerance.coverage(q-1)
        assert info.rate<Fraction(q-1,q+3)
        print("formula scaled deficit",q,float(q*(1-info.rate)))
