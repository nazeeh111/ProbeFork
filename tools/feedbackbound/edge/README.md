# One changed test when only one purchase is possible

With a single purchase, capping the size of an indistinguishable class
on one instrument can give a different answer from capping it on both.
The smallest example uses four names and three tests.

The setting is a fair choice of A or B. Each instrument has the same
$N$ equally likely names and $m$ binary measurements. The instruments
differ only on test $e$. Both tables are public. The controller chooses
one test or stops. A reader who knows the setting gives credit for each
name resolved to its exact complete response class, including a tie.
There are no free specimen readings.

This is the [order-zero case](../DENSITY.md) with $k=0$. The matching
condition on the empty batch is automatic. Positive-order profiles and named
diagnoses are free to differ. We allow signed relabelings of tests.

| Information before the purchase | Pooled optimum out of $2N$ |
|---|---:|
| Neither setting nor extra signal | $R$ |
| Which tests can give both answers on the actual setting | $M$ |
| Counts of both answers for each test on the actual setting | $C$ |
| True setting | $A$ in the [general notation](../README.md) |

The mask never restricts which test can be chosen. An immediate success
survives any purchase. Thus for these primary scores we may always use
the purchase. When a signal differs between the settings it reveals the
setting, and otherwise the two settings must share one choice.

## The exact range

Let $W$ be a positive integer class-size cap. The general bound
is $C-M\le W$. Equality is possible with **one changed test** exactly
under the following conditions.

| Where the cap holds | Conditions |
|---|---|
| At least one setting | $m\ge3$ and $W+3\le N\le W(1+2^{m-1})$ |
| Both settings | $m\ge3$, $W\ge2$ and $2W+1\le N\le W(2+2^{m-2})$ |

The probability gain is $W/(2N)$ at saturation. At every positive
matching order the [higher-order construction](../DENSITY.md) already
achieves its full range with one changed column and both caps.

### Four names

Write the three test answers in the order $e,x,z$.

| Name | A | B |
|---:|---|---|
| 0 | 110 | 110 |
| 1 | 010 | 110 |
| 2 | 000 | 100 |
| 3 | 001 | 001 |

All tests vary in both settings. Any common choice earns two successes
across both settings. The number of positive readings of $e$ is one
on A and three on B. With this disclosure choose $e$ on A to identify
name 0 and $x$ on B to certify the tie of names 0 and 1. The pooled
count rises from two to three. The cap $W=1$ holds on A. Requiring it
also on B would make a one-unit gain impossible.

The [full optimum](MAXIMUM.md) also covers cases where the bound
cannot be reached. With both caps and $W\ge4$ the greatest
probability gain occurs at a smaller population than the greatest
count gain.

## Why the ranges are necessary

An advantage requires equal masks and different counts. Copy a splitter
that is optimal on B onto the capped setting A. With just two classes
on A, any splitter resolves both. With three, each splitter resolves
at least one name and at most $W$, so the loss is at most $W-1$.
With four or more classes, at most one can be isolated, so the loss
is at most $W$. A setting with no splitter is already resolved. This
proves the bound using a cap on just one side.

For equality, A must have a test isolating a class of size $W$.
The opposite branch must have at least three other classes, encoded
using $m-1$ bits. Their sizes are between one and $W$. This gives the
first range, including the width restriction.

When both caps hold, apply the same argument in both directions.
Each setting must admit an isolating test earning $W$. Any such test
must earn zero on the opposite setting, since a positive cross-score
would bring the common choice within less than $W$ of the known score.

Call a test ordinary if it is common to both settings. The two
isolating tests differ, so at least one is ordinary, say $x$ on A.
Its successful branch contains exactly $W$ names at one ordinary word.
Those same names in B must split between the two $e$ values. This
forces $W\ge2$. Both branches of $e$ on B contain a nonempty proper
part of the group. If either branch were pure it could contain only
names from that group and hence fewer than $W$. With at least four
classes on B, the other branch cannot also be pure. Therefore B's
isolating test is another ordinary test $y$.

The two isolated groups are disjoint. If they shared a name, the two
ordinary words would be the same, so the successful $y$ branch on B
would be the successful $x$ group on A. That would give $y$ a positive
cross-score. There must be at least one further name. Otherwise A would
have only its one isolated class and at most two classes in the other
group. All further names are fixed on $x,y$ to the opposite answers
from their isolating branches. They occupy at most $2^{m-2}$ full
words, each of size at most $W$. This proves the second range.

## Constructions

In each construction only $e$ changes. A label $z$ is read one binary
position at a time. Filling labels means using consecutive integers,
with $2W$ names per label except possibly the last. When a filled label
is split, distribute its names nontrivially between the two $e$ values,
with neither side exceeding $W$. A lone name takes $e=0$.

### One cap, $N\le3W+1$

Set $u=\min(W,N-W-2)$ and $v=N-W-u-1$. Both lie in $[1,W]$.
Use ordinary readings $x$ and an $(m-2)$-bit label $z$.

| $x$ | $z$ | Names | $e$ on A | $e$ on B |
|---:|---:|---:|---:|---:|
| 1 | 0 | $W$ | 1 | 1 |
| 1 | 0 | $u$ | 0 | 1 |
| 0 | 0 | $v$ | 0 | 1 |
| 0 | 1 | 1 | 0 | 0 |

The two counts of positive $e$ readings are $W$ and $N-1$.
The test earns $W$ and one. Buying $x$ earns zero and $W+u$.
Any label test earns at most one per setting. The masks agree,
so $R=M=W+u$ and $C=2W+u$.

### One cap, $N>3W+1$

Place $W$ names at $(x,z)=(1,0)$ and $2W$ at $(0,0)$.
Fill the remaining names at $x=0$ with labels beginning at one.
There are enough labels by the upper bound and the first has at
least two names. On A give the $x=1$ group reading $e=1$ and
split each filled label at $x=0$, including label zero. On B
set $e=1$ precisely at $(0,0)$.

The positive $e$ count on A exceeds $2W$, while on B it equals
$2W$. The masks agree. Test $e$ certifies zero and $2W$, while
$x$ certifies $W$ on each setting. Every label test has both
zero-label groups on its negative side. Its positive side can
resolve a class only when it contains exactly one label. That
earns two pooled successes for a singleton and at most $2W$
otherwise, since larger groups are split on A. Thus $R=M=2W$
and $C=3W$.

### Two caps

Use ordinary tests $x,y$ and an $(m-3)$-bit label. Put $W$ names
at each of $xy=10$ and $xy=01$, all with label zero. On A give
the first group $e=0$ and the second group a single one among
zeros. On B give the first group a single zero among ones and the
second group $e=1$. Fill the remaining names at $xy=00$, starting
at label zero. Split each filled label identically on both sides.

The two positive $e$ counts differ by $2W-2$. Test $x$ earns
$W$ only on A, and $y$ earns $W$ only on B. In either setting
$e$ can resolve at most one name. On any label test the two
large groups share the negative branch. Only a singleton in
the remaining labels can yield a success on the positive branch.
Since $W\ge2$, this proves $R=M=W$ and $C=2W$.

## Reproduce

Run from the repository root with Python 3.11 or later. These checks
need only the standard library and the local package.

~~~sh
python -BS -m tools.feedbackbound.edge --case 3 1 4
python -BS -m tools.feedbackbound.edge --case 3 2 5 --both
python -BS -m tools.feedbackbound.edge --best 3 4 6 --both
python -BS -m tools.feedbackbound.edge
~~~

A case takes the number of tests, the class cap and the population in
that order. The output gives the two response tables as hexadecimal
column masks, with name zero in the lowest bit. Test 0 is $e$. The
payoffs count certificates for each possible purchase. Use `--case`
for a witness attaining $W$ or `--best` to find an optimum even if
it falls short. The default
command checks the [recorded evidence](verified.json), while
`--print` emits a fresh calculation. [The generator](__init__.py)
provides `bounds(m, w, both=False)` and `pair(m, w, n, both=False)`.
The default expansion limit is 4,096 for either dimension.

[The verifier](verify.py) compares exhaustive one-step scoring with
the packaged oracle for 5,490 one-cap constructions and 2,728 two-cap
constructions. It includes every admissible population at widths 3
through 7 and caps 1 through 9. It also executes 280 public episodes
including two deliberate changes to the four-name witness. Equalizing
the $e$ counts removes the advantage. Making $e$ constant on B alone
gives the entire advantage to the mask. A second changed column and
six impossible parameter combinations must be rejected.

[The separate census](census.py) considers all ordered pairs of
complete-word multisets whose ordinary projections agree. Such a pair
admits an alignment of names changing at most $e$. Unchanged pairs
are included as controls. The grid covers $N=1,\ldots,13$ for widths
two and three, and $N=1,\ldots,9$ at width four. The census has
266,223,514 ordered pairs. On 14,129,456 pairs counts earn more
than the mask. Using the smaller of the two observed class maxima
as $W$, 1,664,832 pairs saturate the bound. Of these, 284,384
also have the same maximum on both settings. The verifier checks
the [optimal premium](MAXIMUM.md) in 414 comparisons across both cap
conventions, including populations where it falls short of $W$.

The census groups ordinary histograms under common permutations and
polarity flips of their bits. For each histogram it enumerates the
positive $e$ counts independently at each label and groups identical
payoff records. These reductions retain multiplicity. With
$L=2^{m-1}$ ordinary labels, the total number of ordered pairs must
be the coefficient of $z^N$ in $[(1+z)/(1-z)^3]^L$. A label of
mass $r$ allows $(r+1)^2$ allocations on the two settings. Each
entry `[W, one, both]` in the receipt gives the numbers saturating
at that cap, with equal maxima required for the final entry.
The all-size proof above is separate from the finite enumeration
and the [formal upper bounds](../README.md).
