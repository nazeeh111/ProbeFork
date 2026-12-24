# Exactly ten sufficient triples with two purchases left

**The ten triples are $\{28,29,j\}$ for $j\in\{0,1,2,3,4,5,6,7,20,30\}$.** Each determines the exact best certified count for every legal opening. No pair always determines an optimal opening.

This result uses the exact [selector features](../../probefork/selector.py), indexed from zero. Assume a uniform prior, distinct complete binary words and two remaining purchases. The coordinate subset is fixed across instances and applied to every legal action. A rule may compare these projected vectors jointly and use the original population $N$, live count $S$, width $m$, legal action indices and remaining budget. It has no access to the response table or previous feature vectors.

## Why all ten work

Let $s\le t$ be the two child sizes in encoder order. With one purchase left, a singleton is already identified and a pair of distinct rows can be separated. On a larger child, a binary split certifies at most one row. It can do so exactly when that child's isolation fraction is positive. Coordinates 28 and 29 give these fractions, with zero by convention for a singleton.

It suffices to distinguish $s=1$, $s=2$ and $s\ge3$. In the first two cases $t=S-s$. In the third both children have at least three rows.

- Coordinates 0 through 7 each determine a branch size $u$. The successive pairs give $u/N$, $u/N$, $u/(u+2)$ and $1/u$. Even indices describe $s$ and odd indices describe $t$.
- Coordinate 20 times $m$ counts distinct nonconstant cuts of the smaller child, up to exchanging the sides. Zero cuts means one row. Exactly one cut means two rows. With just one cut, every test is constant, that cut or its complement, so at most two distinct signatures are possible.
- Coordinate 30 is the largest, over rows in the smaller child, of the smallest fraction left with the row after a split. It is zero precisely at size one. If coordinate 28 equals one, every row can be isolated, so coordinate 30 equals $1/s$. Thus $s=2$ exactly when coordinate 28 is one and coordinate 30 is one half.

## Why all other triples fail

The [seven swaps](classification.json) use 16 distinct rows, 11 columns and the same prior observation of test 7 returning zero. The number of survivors can differ between examples. Within each swap the surviving row indices and legal actions stay fixed. Every full column is nonconstant and distinct up to complement, as are all active splits on the survivors.

Each exchange moves the unique optimal test. Write $D_i$ for all coordinates that change at any legal index on exchange $i$. A sufficient set must meet every $D_i$. Otherwise the two inputs to the rule are identical despite requiring different choices.

1. The first three sets are disjoint. They are $D_1=\{24,28\}$, $D_2=\{25,29\}$ and $D_3=\{0,\ldots,7,10,11,12,13,18,19,20,21,30,31\}$. A triple must take exactly one element of each.
2. The fourth swap changes only $15,17,23,29$, forcing 29. This excludes 25. The fifth changes only $14,16,22,23,25,26,27,28$, forcing 28.
3. Neither remaining swap changes 28 or 29. Their intersection with the third set is $D_3\cap D_6\cap D_7=\{0,\ldots,7,20,30\}$. This eliminates the other 5,974 triples.

## Reproduce

From the repository root with Python 3.11+, run either check.

~~~sh
python -IBS tools/twoleft/classify.py --standalone
python -BS -m tools.twoleft.classify
~~~

The [checker](classify.py) reconstructs rational observations and tries every pair of second actions, one for each answer. It tests the ten count formulas on every legal opening, then checks the coordinate intersections over all singletons, pairs and triples. The second command also checks the portable encoder and its float32 conversion on these examples, the oracle and the deployed two-step rule. Both compare the recomputed receipt with the saved file. Add `--print` to emit the JSON instead.

In the receipt, bit $i$ of each integer in `columns` gives the reading on row $i$. Exchange the two column indices in `swap` to get the partner. The forced counts in `q` follow the order of `active` before the exchange. The entries of `changed` cover all legal actions. The classification assumes exact coordinates, with no assertion about arbitrary rounding or the presence of [duplicate complete words](duplicates.md).
