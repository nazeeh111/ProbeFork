# Row counts for a binary certification gap

The setting is a uniform list of distinct complete binary response words, with unit-cost measurements, success on singleton leaves and a hard path budget $k+1$. Both arms have $N$ rows, equal labeled laws through order $k$ and matching indexed cell-size multisets. The finite enumerations additionally impose one changed column and strict resolution gain in both arms. Reordering rows inside an old class never affects this objective.

## An elementary lower bound for every order

**Proposition.** For $k\ge 2$, an optimal-value gap or disjoint sets of optimal first tests require even $N\ge 2^k+6$. This lower bound only needs the labeled $k$-test counts and the indexed $(k+1)$-test cell-size multisets. The menus may differ on multiple columns.

Fix a set $S$ of $k+1$ tests. The signed difference of its labeled counts sums to zero along every coordinate, so it is $d$ times a checkerboard. If nonzero, choose the sign of the checkerboard so that $d$ is a positive integer. Write $h_w$ for the smaller of the two counts at outcome $w$. Arm A adds $d$ to $h_w$ on the positive squares, and arm B on the negative squares. Include the empty cells when computing the profile, which adds the same number of zeros in either arm. Equality of the profiles gives the polynomial identity
$$
0=(t^d-1)\left(\sum_{w\in +}t^{h_w}-\sum_{w\in -}t^{h_w}\right).
$$
Therefore the two multisets of $h_w$ agree, and $N=d2^k+2\sum_{w\in+}h_w$ is even. If every labeled $(k+1)$-test count agrees, all trees of that depth have the same score.

Suppose $N<2^k+6$. For $d\ge2$ this forces $k=2,d=2,N=8$ and all $h_w=0$. For $d=1$, each half of the checkerboard has total common mass at most two. The nonzero entries of $h$ are thus all equal to one or all equal to two.

Now freeze any depth-$k$ prefix without repeated tests, and consider any possible last test at one leaf. Apply the preceding argument to the union of its index and the prefix indices. Its two children are opposite squares. If the two $h$-entries agree then the split sizes agree up to order. If they differ, we must have $d=1$ and a single nonzero entry of size one or two. Such a leaf has size two or three. At size two some remaining test distinguishes the pair, and at size three some remaining test splits one against two, since full words are distinct. Their best scores are always two and one respectively. Thus even in these exceptional cases the optimum final score is determined. The best completion of every common prefix agrees, so all forced-root optima also agree. $\square$

The ten-row seed attains the lower bound at $k=2$, both for an optimal-value gap and for a difference in whether adaptivity helps. This is row-minimal even if there are more tests and more changed columns. The lower bound applies to optimal expected posterior entropy and expected survivor count as well, since the forced optimal splits at size two or three also minimize those costs.

## Exact five-test results

At $k=2,m=5$ the budget is three. Let $x,y$ be the two vectors of optimal counts with the first probe prescribed, $a=\max x$, $b=\max y$, and $f$ the common best fixed count. Define $D=a+b-\max_i(x_i+y_i)$. Then $D>0$ means the optimal-root sets are disjoint. With a common first-action distribution followed by unrestricted continuations, the equal-prior loss relative to a policy knowing the arm is $D/(2N)$. A deterministic root attaining the largest sum suffices. Under the hierarchy's conditional-summary rule the same expression is exact at order two, since after the first test the available conditional labeled pair laws determine the best two remaining purchases.

| Property | Minimum rows | Forced counts in A | Forced counts in B | Fixed | $D$ |
| --- | ---: | --- | --- | ---: | ---: |
| Unequal values and unequal adaptivity benefit status | 10 | 6,6,5,6,7 | 6,6,5,6,6 | 6 | 0 |
| Disjoint optimal roots, each unique | 12 | 5,6,5,5,5 | 6,5,5,5,5 | 5 | 1 |
| Unequal values and disjoint optimal roots | 14 | 5,5,4,4,4 | 3,3,4,4,4 | 3 | 1 |

No five-test pair in this enumeration simultaneously has disjoint optimal roots and an adaptivity benefit in only one arm.

The greatest possible equal-prior first-action loss is **$1/14$**. A fourteen-row witness has $x=(5,4,4,4,3)$, $y=(3,4,4,4,5)$ and $f=3$. The common middle actions score four in either arm, so the same witness has worst-arm loss $1/14$ at the optimum for that criterion. In particular, both arms have identical adaptive and fixed values despite a strict first-action penalty. The largest normalized value gap is **$1/8$**, from a sixteen-row witness with $x=(4,5,3,3,5)$, $y=(3,3,3,3,3)$ and $f=3$. Among examples with both a value gap and disjoint roots the greatest equal-prior first-action loss is **$1/28$**, attained by the fourteen-row example above.

The hierarchy's parity construction transports these examples to every $k\ge2$. The fractions $1/8$ and $1/14$ respectively remain achievable as a value gap and as regret for the restricted policy with conditional summaries. In the latter claim the common decision is the first paid seed test after simulating free shares. The lifted arms have common optimal first bit tests when $k>2$. Asking the free bit probes first and then using a highest-sum seed root followed by the conditional pair laws attains the bound. The extremality claims concern five tests only.

## Reproducible finite certificate

In the machine output, bit $w$ of a support integer records whether full word $w$ is present. The upgraded test reads its most significant coordinate. Old test $j$ reads bit $j$ starting at zero. Sort by old word, then upgraded bit, to recover aligned row identities.

A possible old word has multiplicity zero, one or two. At multiplicity two both outcomes of the upgraded test are present in both arms. At multiplicity one the new bit either agrees or flips. Let $P,Q$ be the disjoint, nonempty sets of old words flipping in the two directions. Equal new-bit marginals and joint laws with each old test are exactly equality of $|P|,|Q|$ and of their one-counts on each old coordinate. Cases with no change in full support have equal scores and are omitted. Grouping all subsets of the sixteen old words by those five counts and taking disjoint pairs produces 6,849 unordered trades. Permuting and complementing old coordinates gives 71 orbits.

| Changed old words | Unordered trades | Orbits |
| ---: | ---: | ---: |
| 4 | 100 | 4 |
| 6 | 432 | 3 |
| 8 | 1,990 | 25 |
| 10 | 2,256 | 9 |
| 12 | 1,960 | 23 |
| 16 | 111 | 7 |

On the remaining old words choose subsets $L,H$ carrying a common zero or one respectively. They can overlap and strict refinement requires $L\cap H\ne\varnothing$. For an old subset $J$ let $F_J(X)$ be the histogram of cell sizes in the projection of set $X$, padded with zeros. The two arms have low and high layers $(P\cup L,Q\cup H)$ and $(Q\cup L,P\cup H)$, up to orientation. Thus for every remaining profile check we require
$$
F_J(P\cup L)-F_J(Q\cup L)=F_J(P\cup H)-F_J(Q\cup H).
$$
Only $|J|=2,3$ remain in the five-test case. Grouping each possible layer by its ten differences is an exact way to enumerate compatible pairs. Exchanging $L,H$ amounts to flipping the new bit and swapping arms. Counts in [the results](enumeration.tsv) weight the underlying trade by twice its orbit size and each unordered layer pair by two when distinct. They count ordered pairs of distinct supports with fixed test indices and bit labels, ignoring permutations of hypothesis identities. The strict column counts pairs before the profile constraints.

For each retained support the solver enumerates the two children of each possible first action and maximizes independently in each child, ending at singleton cells. Root values are compared using only certified-row counts. Fixed values use all ten triples, as a smaller set cannot do better than its supersets. The separate Python implementation starts from signed half-tables, obtains symmetry orbits by a generator search, uses integer histogram encodings, and evaluates each two-test prefix directly. The witness checker reconstructs row identities, checks every subset profile and every required labeled law, then calls the repository Oracle.

## Information and posterior size

The same search minimizes $P=\prod s^s$ for expected posterior entropy and $Q=\sum s^2$ for expected posterior set size. An empty cell contributes one to the product. The values of the objectives are $(\log_2 P)/N$ and $Q/N$. The C++ search computes both by separate Bellman recursions at each node. Products fit in 64 bits because every terminal size is at most four and $N\le28$. The Python recheck uses a different observation. Among three remaining binary coordinates an optimally balanced final split is possible for every support size except certain four-point sets. For size five, failure of a 2 against 3 split would force all three coordinates, after complementing, to have only one positive each. Three ones cannot cover five distinct words. For size six, a coordinate distinguishing the two missing words gives a 3 against 3 split. The exceptional four-point sets are exactly Hamming balls of radius one, since after complementing the three one-counts are all one and four words must be distinct.

**Twelve rows** is the smallest library exhibiting an information or posterior-size gap in this five-test enumeration. The smallest positive normalized gaps occur at twenty rows. The twelve-row witness below has the same forced certification counts in both arms. The fourteen-row joint witness simultaneously changes all three objectives and has disjoint optimal certification roots. In the final sixteen-row example, adaptivity helps in A alone for all three objectives. The [separate proof](../../docs/information.md) covers every order and every strictly convex cost summed over leaf sizes.

| Witness | Full-support masks A, B | Adaptive certified counts | $P_A,P_B$ | $Q_A,Q_B$ |
| --- | --- | --- | --- | --- |
| First information gap | 2399570953, 2399767558 | 6, 6 | 256, 432 | 20, 22 |
| Joint gap and disjoint roots | 3894318976, 3784220176 | 5, 4 | 4096, 6912 | 26, 28 |
| Simultaneous benefit discrepancy | 3442068294, 3441871689 | 4, 3 | 65536, 186624 | 32, 36 |

In each line the best fixed information and size costs equal B's adaptive costs. As negative controls, the repository's original ten-row pair has $(P,Q)=(16,14)$ in both arms and its sixteen-row pair has $(186624,36)$ in both arms.

## Six tests and higher orders

At $k=3,m=6$ the exact row minima are **16** for a certification value gap, **18** for a difference in whether adaptivity helps certification, and **18** for disjoint optimal certification roots. The finite enumeration stops at 18. No pair up to this cutoff simultaneously has unequal certification values and disjoint optimal roots.

| Property | Rows | Full-support masks A, B | Forced A | Forced B | Fixed |
| --- | ---: | --- | --- | --- | ---: |
| Unequal values | 16 | 2452219244218237078, 2452219437491765353 | 13,12,13,12,12,12 | 12,12,12,12,12,12 | 10 |
| Adaptivity helps A alone | 18 | 4629713155826723945, 4629712962553195670 | 15,14,13,14,8,14 | 14,14,13,14,8,14 | 14 |
| Disjoint and unique roots | 18 | 6829711367870825, 6829518094342550 | 14,14,15,12,8,14 | 15,14,14,12,8,14 | 10 |

To enumerate these trades, split the change along the fifth old bit. Vanishing moments through degree two require each half to have vanishing moments through degree one. Conversely it suffices to take any two such halves whose six remaining pair moments cancel. Include the empty half. For up to 18 rows strict improvement permits at most 16 changed words. The unordered trades have counts 260, 3712 and 21600 at volumes 8, 12 and 16, giving 4, 7 and 39 orbits under old test permutations and complements. The remaining profile checks use old subsets of size three or four. The search keeps $|L|\le|H|$, weighting by two for strict inequality, and enumerates both orders at equality. For each representative trade, the group of old-test transformations sending its unordered pair to itself acts on $L$. Only a least representative $L$ is needed, weighted by the group size divided by the number fixing $L$, since all $H$ are still scanned. The original [up-to-sixteen check](six.tsv) without this latter reduction and the [up-to-eighteen check](eighteen.tsv) agree on every overlapping tally.

Using these six-test examples as seeds in the parity lift with $k-3$ auxiliary bits gives, for all $k\ge3$, a certification value gap with $2^{k+1}$ rows and a discrepancy in whether adaptivity helps with $18\cdot2^{k-3}$ rows. These lifts preserve their seed probability gaps. Smaller supports are possible when only a nonzero gap is required.

## Minimum rows at width $k+3$

Under the one-column strict refinement, uniform-prior and matching conditions above, let $n_k$ minimize the row count for unequal optimal adaptive certification values. Let $b_k$ require that adaptivity beat the best fixed subset in only one arm. The [order-four certificate](extension/fourth.md) proves **$n_4=b_4=26$** at seven tests and budget five. Two implementations exclude the reduced 24-row boundary. The 26-row witness certifies 23 versus 22 rows adaptively, with 22 fixed in either arm.

At order five the [bounds](extension/README.md) give $42\le n_5\le44$ and $42\le b_5\le46$. The table there gives intervals through order eight. The bounds leave exact row minima open here for $k\ge5$. The order-four certificate concerns the two certification criteria above. It gives no minimum for disjoint roots or other objectives.

The [lower bound](extension/asymptotic.md) and [constructions](extension/construction.md) give
$$
n_k=2^k+2k-2\sqrt{2k}+O(1),\qquad b_k=2^k+2k+O(\sqrt{k}).
$$
The bounds on $n_k$ differ by at most eight rows for $k\ge54$. These constructions separate the counts by one. [Sparse replication](extension/sparse.md) treats the different case of placing common rows at a single auxiliary word and gives a finite stabilization rule for each seed.

Run `python3 -I -S -B tools/extrema/extension/reproduce.py` from the repository root for the [supplementary checks](extension/README.md#reproduction), including the independent enumerations. The commands below cover the original five- and six-test results.

## Commands

From the repository root run the following commands. All build products stay in the same scratch directory. The tools use only the C++17 and Python standard libraries, except that `verify.py` also imports the local ProbeFork package.

```sh
mkdir -p work/extrema
cd tools/extrema
c++ -std=c++17 -O3 -Wall -Wextra -pedantic enumerate.cpp -o ../../work/extrema/enumerate
../../work/extrema/enumerate > ../../work/extrema/enum.tsv
cmp enumeration.tsv ../../work/extrema/enum.tsv
c++ -std=c++17 -O3 -Wall -Wextra -pedantic six.cpp -o ../../work/extrema/six
../../work/extrema/six 18 > ../../work/extrema/eighteen.tsv
cmp eighteen.tsv ../../work/extrema/eighteen.tsv
python3 -I -S -B witnesses.py
python3 -I -S -B verify.py
python3 -I -S -B recheck.py
```

The five-test enumeration covers all row counts under the stated conditions. At least four old words change and each of these has multiplicity one, so a nontrivial pair has at most $4+2(16-4)=28$ rows. The enumeration excludes supports that agree after a row permutation, which cannot witness any reported difference. The six-test enumeration is a bounded certificate for certification through eighteen rows. The checks are independent implementations in the same project.

## Independent tally of the information gaps

The [second enumeration](recheck.txt) reproduces all five-test counts. Among 19,590,876 ordered, profile-matched pairs of distinct supports with strict refinement, 705,792 have different adaptive entropy optima. Exactly these pairs have different optimal expected posterior sizes, always in the same direction. Orient the pairs toward larger product cost. The only observed changes $(P_{\rm high}/P_{\rm low},Q_{\rm high}-Q_{\rm low})$ are $(27/16,2)$ and $(729/256,4)$. The latter occurs only at sixteen rows. The [sixteen-row information witness](../../docs/information.md) therefore attains the greatest possible entropy gap $\log_2(729/256)/16$ and the greatest expected posterior size gap $4/16$ under these five-test assumptions. These finite extrema make no assertion about larger menus.

## Independent implementation

A separate [C++ enumerator](audit/finite.cpp) avoids the layer stabilizer reduction used for six tests. Its own [checker](audit/verify.py) reconstructs the claims from the published counts. It reads the saved outputs in this directory, so testing those claims requires only Python. The separate [convex family audit](audit/family.py) also tests the general extension and enumerates all 256 subsets of the three-bit cube. Reproduce from the project root.

```sh
python3 -I -S -B tools/extrema/audit/verify.py
python3 -I -S -B tools/extrema/audit/family.py
mkdir -p work/extrema
c++ -std=c++17 -O3 tools/extrema/audit/finite.cpp -o work/extrema/audit
work/extrema/audit 5 > work/extrema/five.txt
work/extrema/audit 6 > work/extrema/six.txt
cmp tools/extrema/audit/five.txt work/extrema/five.txt
cmp tools/extrema/audit/six.txt work/extrema/six.txt
```

All five-test counts and all six-test counts through 18 rows agreed. These are independent implementations within the project. The Lean scope is [listed separately](../../formal/README.md).
