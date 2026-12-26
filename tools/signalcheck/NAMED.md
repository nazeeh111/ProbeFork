# Cost separation when every fixed batch agrees

For two equally reliable signals, how different can the minimum
measurement costs be if the instruments have the same performance on
**every fixed batch, down to the names identified**?

Use the [one-question model](README.md), with one changed test $e$,
equal labeled counts through order $k$, and budget $k+1$. Each setting
has $N$ distinct full words. Both the setting and the names within it
are uniform. For every subset of tests require equal multisets of
nonempty cell sizes and the same set of singleton names. An arm-aware
reader checks the result at the end. The controller favors success
over every purchase saving.

Write $G$ for the minimum expected number of purchases with flips
minus that with erasures, comparing count-optimal policies at the
same strength. For $0<\lambda<1$ the sharp bounds are

| Matching order | All such pairs | If no signed permutation matches the full tables |
| --- | --- | --- |
| $k=1$ | Maximum $\max(0,\lambda/2-2/5)$ | Always zero |
| Every $k\ge2$ | Supremum $\lambda/2$, unattained | Same supremum, unattained |

A signed permutation renames tests and may complement individual
outputs. At either endpoint of the strength interval the two optimal
costs coincide. The sharpness examples for $k\ge2$ change only a
vanishing fraction of names. Their success probabilities also tend
to zero. The cost gap is an absolute number of purchases per trial.

## Why equality fails

By the [channel calculation](COSTS.md#all-finite-channels-on-the-same-bit),
the gain from erasure at a fixed count-optimal prefix is $\lambda$
times the sum of one-sided cell sizes, divided by $2N$. Each size is
measured in one setting. A cell is one-sided if a last test can
isolate a survivor on just one setting. At most $N$ names can lie in
such cells. The flip can use the same prefix as the best erasure
policy, proving $G\le\lambda/2$.

Suppose equality holds. The minimizing erasure prefix must put all
mass in one-sided cells and also minimize the flip cost. Each cell
has at least four names per setting. Indeed any two or three distinct
words admit a singleton split. A full-support flip forces a purchase
everywhere, so the minimum flip cost would be $k+1$. The same counts
can be earned with raw readings by buying a productive test at each
cell regardless of the message.

Every path to such a cell must already have used $e$. Otherwise the
surviving names are identical and the named match gives the same
last-test successes. Every success of the raw rule must be on a
changed name, since an unchanged name follows the identical path and
would be certified on both settings.

At a node querying $e$, take the continuation with the larger number
of successes summed across settings. Use that continuation for both
readings of $e$. Each of its successes still occurs. Each also gives
a second success on the opposite setting, since that name reverses
its reading, repeats all the ordinary answers, and is identified by
the same batch. The count cannot fall. The decisions below this node
can now be made before buying $e$ by simulating the selected answer.
Each last cell of the selected subtree has just one winning name,
isolated by one ordinary test. On the other answer to that ordinary
test, neither that name nor its copy in the opposite setting can
survive. No other required winner is on that path. This answer
occurs with positive mass, so stopping there without $e$ strictly
reduces the cost while retaining the count. This contradicts the
minimum flip cost. The proof uses the named match and does not
need the profile condition.

An integer version records a necessary limitation of near-equality.
If one-sided cells cover at most $N-1$ names per setting on a
minimum-cost erasure prefix, the upper bound is
$G\le\lambda(N-1)/(2N)$. If they cover all $N$, postponing the
purchase as above saves at least one whole purchase in pooled cost
relative to flipping on the original prefix. This gives
$G\le\lambda/2-1/(2N)$, a stronger bound. Thus approaching
$\lambda/2$ at a fixed positive imperfect strength requires
$N\to\infty$. At fixed order this forces the success probability
to zero, since even a known setting permits at most $2^{k+1}$
successful names.

## All orders from two onward

Fix $d\ge3$ and put

$$
L=2^{k-2},\qquad n=60+2^{d+1},\qquad N=Ln.
$$

The construction below has $24L$ changed names. For every strength,
the optimal pooled count is $6L$. Below strength one, the minimum
pooled costs are

$$
C_{\rm flip}=2N(k+1),\qquad
C_{\rm erase}=2N(k+1)-L(n-31)\lambda.
$$

It follows that $G=(\lambda/2)(1-31/n)$, tending to the claimed
supremum at each fixed $k$. The known-setting optima differ, which
also rules out any signed permutation.

### The eight-test core

Start with the [38-name seed](../../paper/rows-proof.tex), ordinary
bits numbered 0 through 5 and changed bit $e$ numbered 6. The
[constructor](direct.py) lists its column masks. Add a marker at
bit 7, zero on the old names and one on 24 new names. The ordinary
site is the integer encoded by bits 0 through 5, least significant
bit first.

* Add an unchanged singleton with $e=1$ at each of sites 2 and 42.
* At each of sites $3,6,10,11,34,35,38,39,43,46,47$ add one name
  at each $e$ reading. Exchange the two readings on B only at 47.

This gives 62 distinct words per setting. Exactly 24 names change.
The additional data bits introduced below start at position 8.

### Enlarge two cells

Give all 62 names a data word of $d$ zeros. For every nonzero
$d$-bit data word append an unchanged pair at site 32 with marker
one and one name at each $e$ reading. This makes $n$ names. The
number of appended pairs is $q=2^d-1$.

The fixed matches reduce to 256 subsets of the eight core tests.
For each such subset, project the extra site-32 pair on the same
tests. The following finite facts are checked in
[`base_check`](named.py).

1. Through two tests the 62-name core has identical labeled counts.
2. For each subset the two profiles agree. Among the one or two
   cells touched by the site-32 pair, the multisets of sizes agree
   separately, including zeros.
3. Compare the singleton names on the core with zero, one or two
   copies of the projected pair appended. The named matches hold
   in all three calculations. The copies in this check represent
   projected words.

On any projection of the data bits, cells with a nonzero data
answer contain only unchanged pairs. Cells with zero data answers
contain the core and some number of copies of the site-32 pair.
Adding those copies increments the touched cells uniformly, so the
second check proves the profiles. Once at least two copies are
present, none of the touched cells can be singletons. The third
check therefore suffices at all multiplicities. Identical added
words on both sides preserve the two-test labeled match.

### The exact three-purchase optimum

No added name can be certified in three tests. For the 24 marker
names this follows by checking every subset of at most three core
tests, since they agree with the original 38 names on the new data
bits. For a data pair with a nonzero observed data bit, the remaining
copies can be separated only by buying all $d$ data bits and $e$.
If all measured data bits read zero, buying fewer than $d-1$ leaves
at least three nonzero data words. With $d-1$ such readings one still
needs $e$ to split the last pair, and even when $d=3$ the original
core still contains names giving the same $e$ answer.

Restrict a tree to the original 38 names. The marker and the data
tests are constant there and can be skipped. For the upper bound on
success, allow the setting to be revealed on the final choice. In the
seed the best raw and revealed counts are both six. The checker tries
all $1+7^3=344$ common prefixes including stops. It finds just one
raw-optimal prefix, and that one spends all 228 purchases on the seed.
In a restricted tree a skipped constant cannot create an extra
arm-aware purchase. Any final purchase depending on the setting can
still be made last, padding first if needed.

Buy test 6, then 5 after zero or 3 after one. In lexicographic order
the four sizes before adding data pairs are $15,16,15,16$. The
outside cells use test 1 successfully on both settings. The middle
cells use test 4 on B alone. They have two positives on A and one
on B. Each data pair adds exactly one negative to each middle cell.
This proves attainability of six, with one-sided total
$16+15+2q=n-31$.

Every count-optimal prefix below strength one must attain six at
zero. Its affine count cannot exceed six at either endpoint. On
restriction to the seed, a constant query or early stop would
contradict the full 228 purchases required there. Thus the two
common choices are forced. All their histories occur on the original
names, so there is no separate prefix for the added names. The
one-sided total gives precisely the two stated prices at $k=2$.
With the setting known, B achieves four and A at most three,
by the same restriction and the separate seed optima.

### Increase the matching order

Replace $e$ by $k-1$ bits whose parity is $e$. More precisely, give
each name all $L$ assignments of $k-2$ fresh bits and XOR their parity
into test 6 on both settings. Only test 6 changes between settings.
Call the $k-1$ bits the shares.

A batch buying all shares is a copy of the original projection with
$e$, one copy per assignment of the fresh bits. A batch omitting one
or more shares has equal labeled counts on both arms because each
old name admits the same number of completions at any observed
share pattern. With two or more shares missing, no name is a
singleton. With one missing, a lifted name is a singleton exactly
when its old name was isolated by the purchased ordinary tests alone.
This proves the fixed matches. In a batch of at most $k$ tests with
all shares present there is room for only one ordinary test, so the
two-test labeled match proves the order-$k$ match.

For counting, pad stops and disallow a fourth ordinary test. Taking
one would leave at least two shares unread and make any success
impossible. Spending that slot on a share cannot hurt. Rename the
share requests in order, since permuting the shares preserves both
tables as multisets. Preload $k-2$ shares. If one is still pending
at the last decision, the tree has used all three ordinary purchases.
The last purchase must be a share, and the remaining shares are
interchangeable within each setting. The simulator can return the
last preloaded answer without using any setting information. In all
other cases the arm-aware decision occurs at its original deadline.

Each preloaded pattern now gives the three-test problem with a known
polarity correction on the remaining share. Thus even revealing the
setting at the last purchase earns at most $6L$. Reading every share
and applying the two ordinary choices of the original tree attains
this count using raw data. The same reduction separately on each
known arm gives at most $3L$ on A and exactly $4L$ on B.

Below strength one every maximizing prefix must already attain $6L$
in raw mode. An optimal raw tree must buy all shares before any
ordinary test. Indeed, if it makes its first ordinary choice before
then, choose a preload agreeing with the shares already seen. That
residual tree opens with an ordinary test, contrary to the forced
opening with $e$. It cannot stop before its first ordinary test either,
since any partial share pattern admits a positive continuation.
With all shares read, each parity branch must make the prescribed
next choice. Replacing a nonoptimal choice would improve the total,
and an equally good alternative would give a second optimal prefix
on the seed. Thus the sizes and final decisions repeat $L$ times.
This proves the cost formulas without assuming that a generic
reordering preserves early stopping costs.

## Why budget two is different

Here $k=1$. A positive gap requires some minimizing erasure prefix
with a one-sided cell. Its first test must be $e$ by the named
match. Rename the arms and polarities so that after $e=0$, test
$t$ isolates a name $x$ on A with $t=1$, and no test is productive
on B. Put $n=\#\{e=0\}$ and $m=\#\{e=1\}$ per arm. As before,
$n\ge4$ and $x$ changes. By the named match it is isolated on B
at $e=1,t=1$. Equality of the $t$ marginals then gives the following
counts of positives.

| | $e=0$ | $e=1$ |
| --- | ---: | ---: |
| A | 1 | $h$ |
| B | $h$ | 1 |

Here $h\ne1$ because B is unproductive at $e=0$. The profile on
$e,t$ requires the two remaining sizes $n-1,m-h$ to match
$n-h,m-1$ as a multiset, including empty cells. Hence $n=m$.
All $t$ positives change because the only positive on A at zero
and on B at one is the changed name $x$.

At $e=1$ there can be no productive test on A. If a test $s$
isolated a changed name there, that name would be isolated on B
at zero. So the isolated name must be unchanged and also isolated
on B at one. Choose polarity so that $s=1$ isolates it. Then all
$s$ positives are unchanged. Their count at zero is some $g\ne1$.
The two positive sets of $s,t$ are disjoint. On $e,t,s$ the
two cells with both $s,t$ negative have sizes $n-1-g,n-h-1$
on A and $n-h-g,n-2$ on B. All other sizes already agree as a
multiset. Matching this pair would require $h=1$ or $g=1$, a
contradiction.

Both cells are therefore one-sided. The prefix earns two successes.
An alternative buys $t$ first, then $e$ only after a positive answer.
It still earns two and saves $2(2n-1-h)$ purchases relative to full
expenditure. When $h\le n-2$, that saving exceeds the $2n\lambda$
from the erasure prefix. The case $h=n-1$ contradicts the
unproductive cell. Only $h=n$ remains, forcing every name to change
and hence a global polarity flip. If $n=4$, the three $t$ negatives
have a singleton split in both settings by distinctness and global
reversal, so buying $t$ first could earn more than two. Consequently
$n\ge5$ for a positive gap. Comparing costs now gives

$$
G\le\frac{2n\lambda-2(n-1)}{4n}
   \le \frac{\lambda}{2}-\frac25 .
$$

For equality take a bit $p$ and all five data words
$000,011,101,110,001$ for each value of $p$. Measure the data bits,
$e_A=p$ or $e_B=1-p$, and $t$ indicating $p=1$ or data word $001$.
The global flip preserves all fixed diagnoses and profiles. Only
the pair $e,t$ has any singleton. The $t$ opening costs 32 purchases
over 20 equally likely trials. Below strength one the $e$ opening
costs 40 with flips or $40-10\lambda$ with erasures. Taking the
cheaper opening in each case gives the claimed maximum.

## Reproduce

Run from the repository root with Python 3.11 or later.

```sh
python -BS -m tools.signalcheck.named
python -BS -m tools.signalcheck.named --check
```

The [finite checker](named.py) verifies the core premises and the
seed's 344 common prefixes. The [receipt](named.json) also gives
independent exhaustive checks for the ten-name example and for
$(k,d)=(2,3),(2,4),(3,3),(4,3)$. These check every fixed subset,
all open segments of both optimal curves, and the prices at boundary
points. The second command checks the package's count curve and ten
exact values per example against the independent results, then matches
the receipt. At $(2,3)$, for example, the count is six in 152 trials
and the costs at half strength are 456 and $456-45/2$.
