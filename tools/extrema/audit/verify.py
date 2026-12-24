"""Independent review of exact finite claims. Read the published tables and the second enumerator output."""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations
import json
from math import prod
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def source(name):
    if name.endswith(".md"):
        return (HERE.parents[2]/"docs"/name).read_text()
    return (HERE.parent/name).read_text()


def tables(output):
    heading = None
    sections = {}
    for line in output.splitlines():
        key, *tail = line.split()
        if key == "evaluated":
            break
        if key in ("changed", "rows", "information", "changes", "target", "witness", "metric"):
            heading, labels = key, tail
            sections[key] = []
        else:
            sections[heading].append((key, dict(zip(labels, tail, strict=True))))
    return sections


def counts(m):
    infile = "five.txt" if m == 5 else "six.txt"
    data = tables((HERE / infile).read_text())
    rows = {int(n): {k: int(w) for k, w in v.items()} for n, v in data["rows"]}
    changed = data["changed"]
    for name in (["enumeration.tsv"] if m == 5 else ["eighteen.tsv", "six.tsv"]):
        expected = tables(source(name))
        for n, record in expected["changed"]:
            current = dict(changed)[n]
            check((current["unordered"], current["orbits"]) ==
                  (record["unordered_trades"], record["orbits"]), (n, current, record))
        if name != "six.tsv":
            check(set(dict(changed)) == set(dict(expected["changed"])), ("volumes", name))
            check(set(rows) == set(map(int, dict(expected["rows"]))), ("rows", name))
        for section in ("rows", "information"):
            for n, record in expected.get(section, []):
                check(all(rows[int(n)][k] == int(v) for k, v in record.items()), (n, record, rows[int(n)]))
        print(name, "all reported trade, orbit and row-count columns agree")
    minima = {k: min((n for n, t in rows.items() if t[k]), default=None)
              for k in ("gap", "benefit", "disjoint", "gap_disjoint", "benefit_disjoint")}
    print(m, "tests. Minimum rows", minima, "matched ordered pairs", sum(t["matched"] for t in rows.values()))
    if m == 5:
        for k in ("max_gap", "max_penalty", "max_joint_penalty"):
            denom = 1 if k == "max_gap" else 2
            print(k, max((Fraction(t[k], n * denom), n) for n, t in rows.items()))
        observed = {(int(n), Fraction(int(v["numerator"]), int(v["denominator"])), int(v["delta_square"])):
                    int(v["pairs"]) for n, v in data["changes"]}
        expected = {}
        for row in source("recheck.txt").splitlines():
            if row.startswith("rows "):
                fields = row.split()
                expected[int(fields[1]), Fraction(fields[4]), int(fields[7])] = int(fields[9])
        check(observed == expected, (observed, expected))
        print("all ratios, signs and counts agree", sum(observed.values()), "uncertainty gaps")
        print("normalized entropy and size gaps, in units log2(27/16) and 2 respectively",
              sorted({Fraction(1 if r == Fraction(27, 16) else 2, n) for n, r, _ in observed}))


def decode(support, m):
    return tuple(sorted((i for i in range(1 << m) if support & (1 << i)),
                        key=lambda i: i % (1 << (m - 1))))


def masks(m, n):
    return [sum(1 << j for j in group) for group in combinations(range(m), n)]


def distribution(rows, mask):
    return Counter(x & mask for x in rows)


def matched(pair, m, k, conditional=False):
    x, y = pair
    check(len(x) == len(y), "size")
    if not conditional:
        old = (1 << (m - 1)) - 1
        check(len(set(x)) == len(set(y)) == len(x), "full duplicates")
        check([a & old for a in x] == [b & old for b in y], "old alignment")
        check(len({a & old for a in x}) < len(x), "missing strict refinement")
    for tests in range(1 << m):
        u, v = (distribution(rows, tests) for rows in pair)
        check(sorted(u.values()) == sorted(v.values()), ("profile", m, tests))
        if tests.bit_count() <= k:
            check(u == v, ("law", m, tests))


def leaf(n):
    # Singleton utility is negated. Last three entries are convex hinges.
    return (-int(n == 1), n**n, n*n, *(max(0, n-j) for j in (1, 2, 3)))


def union(parts):
    cols = list(zip(*parts))
    return tuple((prod if i == 1 else sum)(c) for i, c in enumerate(cols))


def best(options):
    return tuple(map(min, zip(*options)))


@cache
def value(rows, m):
    # Dynamic program on *all* consistent partial assignments, indexed by
    # unordered tests and labeled outcomes. No truth table compression.
    budget = m - 2
    level = {}
    fixed = []
    for tests in masks(m, budget):
        cells = distribution(rows, tests)
        level[tests] = {a: leaf(n) for a, n in cells.items()}
        fixed.append(union(level[tests].values()))
    for depth in reversed(range(budget)):
        previous = {}
        for observed in masks(m, depth):
            previous[observed] = {}
            for answer in distribution(rows, observed):
                options = []
                for j in range(m):
                    col = 1 << j
                    if observed & col:
                        continue
                    larger = level[observed | col]
                    options.append(union((larger.get(answer, leaf(0)), larger.get(answer | col, leaf(0)))))
                previous[observed][answer] = best(options)
        level = previous
    return tuple(-v[0] for v in options), level[0][0], best(fixed)


def witnesses():
    checked = 0
    for name, m in (("enumeration.tsv", 5), ("six.tsv", 6), ("eighteen.tsv", 6)):
        listing = tables(source(name))
        for _, record in listing["witness" if m == 5 else "target"]:
            pair = tuple(decode(int(record[k]), m) for k in "AB")
            matched(pair, m, m-3)
            check(len(pair[0]) == int(record["rows"]), ("n", record))
            (x, a, f), (y, b, g) = (value(rows, m) for rows in pair)
            fmt = lambda v: "".join(map(str, v))
            check(fmt(x) == record["roots_A"].replace(",", "") and
                  fmt(y) == record["roots_B"].replace(",", ""), ("forced", record))
            check(f == g and -f[0] == int(record["fixed"]), ("fixed", record))
            check(b[0] - a[0] == int(record["gap"]), ("gap", record))
            check(max(x)+max(y)-max(i+j for i,j in zip(x,y)) == int(record["penalty"]), ("D", record))
            checked += 1
        for _, record in listing.get("metric", ()):
            pair = tuple(decode(int(record[k]), m) for k in "AB")
            matched(pair, m, m-3)
            for key, rows in zip("AB", pair):
                _, opt, _ = value(rows, m)
                check((opt[1], opt[2]) == (int(record["product_"+key]), int(record["square_"+key])), record)
            checked += 1
    for a, b in ((2399570953,2399767558),(3894318976,3784220176),(3442068294,3441871689)):
        left,right = (value(decode(s,5),5) for s in (a,b))
        check(left[2][1:3] == right[2][1:3] == right[1][1:3], ("information fixed",a,b))
        if a==2399570953:
            check(left[0]==right[0], "first information gap roots")
    print(checked, "reported witness and cost records checked from labeled projections")


def expand(seed, old, r):
    return tuple(tuple((x % (1 << old)) | (z << old) |
                       (((x >> old) ^ (z.bit_count() % 2)) << (old + r))
                       for x in arm for z in range(1 << r)) for arm in seed)


def scaled(metric, f):
    return tuple(v**f if i == 1 else v*f for i,v in enumerate(metric))


def parity_check(seed, width, maximum, conditional=False):
    base = tuple(value(rows, width) for rows in seed)
    histories = 0
    for k in range(width-3,maximum+1):
        m = k+3
        r = m-width
        pair = expand(seed, width-1, r)
        matched(pair, m, k)
        for rows, (original, adaptive, fixed) in zip(pair, base):
            roots, lifted, batch = value(rows, m)
            check(lifted == scaled(adaptive, 1<<r) and batch == scaled(fixed,1<<r),
                  ("lift",k,roots,lifted,batch))
            if r:
                check(all(score == max(roots) for score in roots[(width-1):]), ("shared roots",k,roots))
        # The only histories with no paid decision are proper subsets of
        # the shares. Verify every then-visible summary in the restriction.
        if conditional:
            for subset in range((1<<(r+1))-1):
                tests = subset << (width-1)
                for answer in distribution(pair[0], tests):
                    part = tuple(tuple(x for x in rows if x & tests == answer) for rows in pair)
                    matched(part,m,2,conditional=True)
                    histories+=1
    return histories


def columns_to_rows(strings):
    return tuple(sum(int(v)<<i for i,v in enumerate(row)) for row in zip(*strings))


def original():
    columns = re.findall(r"`([01]{16})`", source("hierarchy.md"))
    pair = tuple(columns_to_rows(columns[:4]+[e]) for e in columns[4:])
    check(len(pair) == 2, "original pair")
    matched(pair,5,2)
    for arm, roots, certificates in zip(pair, ((4,4,4,5,3), (3,4,4,3,3)), ((4,5),(4,3))):
        scores, opt, fixed = value(arm,5)
        check((scores, opt[1:3], -fixed[0]) == (roots, (186624,36),3), "original metrics")
        counts = []
        for tree in ("bcaadee", "debbcae"):
            leaves = []
            for row in arm:
                i=0
                for _ in range(3):
                    i=2*i+1+((row>>"abcde".index(tree[i]))&1)
                leaves.append(i)
            counts.append(list(Counter(leaves).values()).count(1))
        check(tuple(counts) == certificates, ("trees", counts, certificates))
    expected=(((0,1,0),(0,0,1),(2,2,0),(0,0,1)), ((0,0,0),(0,0,1),(2,2,2),(0,0,0)))
    for arm, table in zip(pair, expected):
        for index, scores in enumerate(table):
            branch=index//2
            other=1 if branch else 4
            w = [x for x in arm if (x>>3)&1==branch and (x>>other)&1==index%2]
            got=tuple(list(distribution(w,1<<j).values()).count(1) for j in range(5) if j not in (3,other))
            check(got==scores, ("minimum prefix",index,got,scores))
    print("hierarchy seed and two common policies agree. Conditional histories checked through k=5",
          parity_check(pair,5,5,True))


def info():
    text = source("information.md")
    cols = re.findall(r"`([01]{16})` \| (\d+)", text)
    check(len(cols) == 6 and all(int(s[::-1],2)==int(n) for s,n in cols), "seed columns")
    values = [s for s,_ in cols]
    pair = tuple(columns_to_rows(values[:4]+[e]) for e in values[4:])
    check(tuple(sum(1<<x for x in arm) for arm in pair)==(3442068294,3441871689), "info support")
    expected = re.findall(r"\$([a-e]),([a-e])\$ \| ([0-9]{4}) \| ([0-9]{4})",text)
    check(len(expected)==10,"pair table")
    ids="abcde"
    for col1,col2,*rowscores in expected:
        for arm,tgt in zip(pair,rowscores):
            digits = ""
            for bits in range(4):
                w = [x for x in arm if 2*((x>>ids.index(col1))&1)+((x>>ids.index(col2))&1)==bits]
                digits += str(max(list(distribution(w,1<<i).values()).count(1)
                                  for i,c in enumerate(ids) if c not in (col1,col2)))
            check(digits==tgt, (col1,col2,digits,tgt))
    for arm, count, opt, forced in zip(pair, (4,3), ((2,)*8,(1,1,2,2,2,2,3,3)),
                                      ((4,3,2,3,4),(3,3,2,3,3))):
        roots, adaptive, fixed = value(arm,5)
        check(roots==forced and -adaptive[0]==count, ("information roots", roots))
        check(adaptive[1:]==union(map(leaf,opt))[1:], ("convex", adaptive))
        check(fixed[1:]==union(map(leaf,(1,1,2,2,2,2,3,3)))[1:], ("fixed convex",fixed))
    for arm, target in zip(pair, (((3,2,2),(2,1,3),(2,1,3),(3,2,2)),
                                  ((2,2,2),(3,1,3),(3,1,3),(2,2,2)))):
        for status, expected in enumerate(target):
            w = [x for x in arm if ((x&1)*2+(x>>4))==status]
            check(len(w)==4 and tuple(sum((x>>i)&1 for x in w) for i in (1,2,3))==expected,
                  ("seed conditionals",status,expected))
        for first, second in ((0,4),(4,0)):
            for bit in (0,1):
                w = [x for x in arm if (x>>first)&1==bit]
                balanced = [i for i in range(5) if sum((x>>i)&1 for x in w)==4]
                check(balanced==[second], ("balanced",first,bit,balanced))
    print("all 80 last-purchase entries, forced counts, fixed and adaptive costs and convex hinges agree")
    parity_check(pair,5,7)
    print("simultaneous information witness lifted through k=7, including convex hinges")


def lifts():
    for a,b,m in ((2249810405,2250596825,5), (3458189184,3348090384,5),
                  (3894318976,3784220176,5), (2452219244218237078,2452219437491765353,6),
                  (4629713155826723945,4629712962553195670,6), (6829711367870825,6829518094342550,6)):
        seed=tuple(decode(n,m) for n in (a,b))
        histories=parity_check(seed,m,6,a==2249810405)
        print((a,b), "all lifts checked through k=6", "conditional histories " + str(histories) if histories else "")


if __name__=="__main__":
    if len(sys.argv)==2:
        counts(int(sys.argv[1]))
    else:
        counts(5)
        counts(6)
        witnesses()
        original()
        info()
        lifts()
