# Minimum purchases at the optimum success count

Use the [two families and three information sets](README.md).
Let $K=2^k$, $L=K/2$ and $k\ge3$. Every cost below counts all purchases
over the $2N$ equally likely arm and name pairs, including those ending
without certification. First maximize successes, then minimize this cost.
An unrestricted policy is free to choose its first test and stop early.

| Family and information | Pooled successes | Minimum unrestricted pooled cost |
| --- | ---: | ---: |
| Core, raw | $2K$ | $K(2k+5)$ |
| Core, forecasts or known | $4K$ | $4K(k+1)$ |
| Guarded, raw for $k\ge5$ | $2K+16$ | $K(2k+7)+4k+76$ |
| Guarded, forecasts or known | $4K-6$ | $4K(k+1)+16k+14$ |

The remaining guarded raw cases (successes, cost) are $(24,164)$ at
$k=3$ and $(44,352)$ at $k=4$. The cost on each known guarded arm
is $N(k+1)-1$.

The public controller buys a prescribed prefix of $k-6$ context bits
when $k\ge6$. This preserves maximum successes in all three settings.
It also preserves minimum cost for forecasts and known arms. For raw
readings its **additional** cost above the unrestricted minimum is

| Family | Additional raw purchases for $k\ge6$ |
| --- | ---: |
| Core | $2K(k-6)$ |
| Guarded | $2K(k-7)+12k+56$ |

Both penalties are zero at order 6. At order 7 they are 256 and 140.
The purchase total in `feedback_value` refers to the prefix policy.
The formulas in [recurrence.py](recurrence.py) give unrestricted values.

Two arguments follow. The first combines direct finite values through
order six with structural bounds on trees. The second checks an induction
by exact arithmetic on conditional values.

## Four possible raw paths at a fixed context

Call the $k-1$ context bits and $e$ the $k$ shares. Group core arm and
name pairs by context $c$ and by the value $s$ that $e$ would return,
whether measured or not. There are $2L$ such groups. Each has four
possibilities indexed by $p,b\in\{0,1\}$ with $x=b(1-p)$ and $y=bp$.
The own marker is $x$ for $p=0$ and $y$ for $p=1$. All raw answers
apart from these markers agree within the group.

The following requirements hold on the actual arm, also when the
guard rows are present.

* A $b=1$ success needs the own marker to separate $b=0$ and at
  least $k-1$ of the shares. If two shares are unread, flip two
  unread context bits when $e$ is measured, or one when $e$ is unread.
  The resulting competitor gives the same readings.
* A $b=0$ success needs its own marker and all shares. Without $e$,
  change $p$. Without a context bit, flip that bit and $p$ together.

The two $b=0$ possibilities follow the same path. If they read both
markers they both fail. If the path omits a marker, both names of
the corresponding $p$ fail. Thus each group yields at most two
successes, bounding the pooled raw count by $2K$ plus at most 16
extra successes in the guarded case.

To attain this bound, each group must contribute two. There are two
ways this can happen.

* With both markers on the zero path, both $b=1$ possibilities must
  succeed. One costs at least $k$ and the other at least $k+1$, since
  the latter must read both markers. Each failure costs at least two.
  The total is at least $2k+5$.
* With only one marker on the zero path, the $b=0$ success takes
  $k+1$ purchases and both failures follow this same path. The other
  success costs at least $k$. The total is at least $4k+3$.

## Core

Read $x$. If positive, buy the context. Otherwise read $y$ and buy the
context only on a positive answer. Stop at two negatives. This realizes
two successes and the lower bound $2k+5$ per group.

A reader with forecasts or a known arm can buy the context and $e$,
then buy the marker splitting the two remaining names. Resolving the
entire population uses the full binary capacity $2^{k+1}$ on each arm,
so every successful leaf must have depth $k+1$.

## Guarded raw policy for $k\ge5$

The following common tree identifies both $b=1$ names in each group
and every extra name.

1. Read $x$. On a positive answer the $L$ positive core names and
   the two added names at $c=2$ remain. Buy any $k-2$ context bits.
   If they differ from the corresponding bits of 2, read the last
   context bit. If they agree, buy $z$. On $z=0$ read the remaining
   context bit, and on $z=1$ buy $e$. The per-arm cost including
   $x$ is $Lk+2k+4$.
2. On $x=0$ read $y$. If $y=1$, read all context bits. This costs
   $L(k+1)$ per arm including the first two purchases.
3. On $x=y=0$ read $z$. Stop at $z=0$. Here $2L$ core names per
   arm each used three purchases. At $z=1$ read $w$ and the low
   context bit. On $w=0$ also read $e$. These six names cost 34 per
   arm including the first three purchases.

Summing gives the claimed cost and the maximum possible success count.

## Guarded raw lower bound

For $k=3,\ldots,6$ use the [direct finite search](tree.py).
For $k\ge7$ take a minimum-cost policy achieving $2K+16$ successes.
Every added name must succeed on both arms. Therefore the two $b=0$
failures in the two-marker case now cost at least three each. Stopping
immediately after two negative markers would leave all six added names
with these answers unresolved. Consequently each core group costs at
least $2k+7$. With only one marker the excess over this baseline is
at least $2k-4$.

The total baseline is $K(2k+7)$. By the upper construction, at most
$4k+76$ further purchases are available to cover excess costs in these
groups and the costs of all added names together. We use

$$
2L=2^k>4k+76\qquad(k\ge7).
$$

**The first two marker decisions.** Before the first marker on the
zero path, or between the markers on that path, the policy cannot
buy $z$ or $w$. Either would use a slot needed by the $b=0$ success
in the one-marker case, or by the later $b=1$ success in the two-marker
case. Stopping before a marker cannot attain the required successes.

Suppose instead the first purchase is a share, or after a negative
first marker the next purchase is a share. At least $L$ of the $2L$
groups have a share answer compatible with two extra names on the
same arm with $x=y=0$. For a context bit take answer zero, leaving
the ordinary doubleton at $c=0$. For $e$ either reading leaves one
added name at each of $c=0,1$ on each arm. In every such group the
one-marker case costs at least two excess units. In the two-marker
case both $b=0$ failures must cost at least four, since stopping with
just the share and both markers would leave the two extra names
unresolved. Again there are at least two excess units per group.
The resulting excess $2L$ exceeds the allowance.

Thus a marker is purchased first, and the other marker immediately
after a negative answer. Every $b=0$ core path reads both, so all
$b=1$ names must succeed. The opening cannot be $y$. That would leave
$L+2$ names to resolve per arm in branch $y=0,x=1$ with only $k-1$
tests remaining, exceeding capacity. The policy must open with $x$.

**Two negatives.** At $x=y=0$ a third purchase is necessary to resolve
the extra names. If it is a share, the preceding argument again
forces at least $2L$ excess purchases. If it is $w$, all core names
there give zero and remain pooled with both extra doubletons.
Each would need a fourth purchase. Therefore $z$ is next.

**Costs in the resulting branches.** All $L+2$ names at $x=1$ must be
resolved on each arm. The sum of their further depths is at least
$(L+2)(k-1)+4$. Indeed, a binary prefix tree minimizing the sum of
depths of equal-weight leaves can be taken full. Its depths differ
by at most one, as splitting a shallow leaf and merging a deepest
sibling pair otherwise reduces the sum. For $L+2$ leaves the depths
are $k-1$ and $k$, with four leaves at the longer depth.

On $x=0,y=1$ the same argument on $L$ names costs at least $L(k-1)$
additional purchases. On $x=y=0,z=1$ it costs at least 16 for six
names. The remaining $2L$ names on each arm have paid at least three
each. Adding the initial costs gives exactly the upper construction.

## Guarded known-arm and forecast costs

By the [count reduction](README.md#higher-orders) each individual arm
attains $2K-3$ successes. A common reader with forecasts attains both.
For the cost statement take one known arm and a count-optimal tree.
There are 11 unresolved names. No positive-mass path can stop earlier
than depth $k$. An unresolved stop at depth at most $k-1$ wastes at
least four of the $2K$ full-depth slots. A successful stop that early
wastes at least three slots and at least one more is needed for the
unresolved names.

For $k>6$ there are $k-3$ interchangeable high context bits and seven
permanent positions including the two guard bits. Pad to depth $k+1$,
rename the successive high-bit queries in a fixed order and preload the
first $k-6$ as in the count reduction. At every nonzero preloaded word
the residual core population has 128 names and budget seven. Each such
residual tree must be perfect because the overall optimum equals the
sum of the separate optima. Every one of its 128 terminal slots has
count one.

Suppose an original depth-$k$ path used fewer than $k-6$ high bits.
It must have used all seven permanent tests and exactly $k-7$ high
bits. Its padded last test must be another high bit. Consider the child
where that last bit returns one. Its preloaded word is nonzero. All
permanent readings have been fixed and exactly three high bits remain
unread. With the guards excluded, the child contains either no names
or four, by parity. This contradicts the required one-name slot. The
same argument covers formally completed paths with zero mass.

Every original stopping path already used all mandatory high-bit
purchases by depth $k$. Moving them to the start thus preserves the
stopping depth and population at each leaf. It follows that the
minimum known-arm cost equals the cost with the prescribed prefix.
The order-six residual costs are 951 for the guarded part and 896 for
each pure part. Summing these with the prefix payments gives
$N(k+1)-1$ per arm. The finite forecast trees attain the same pooled
cost, so the known-arm lower bound is sharp for them. Orders through
six are checked directly.

For the raw penalty, the analogous order-six pooled costs under the
prefix are 1,316 and 1,088. With $R=2^{k-6}$ the guarded policy pays
$1316+1088(R-1)+2N(k-6)$. The core policy pays $1088R+2N(k-6)$.
Subtracting the unrestricted totals gives the two penalties above.

## Independent exact induction

From the repository root run

~~~sh
python -BS -m tools.forecastcheck --only unrestricted
~~~

[The integer checker](recurrence.py) uses a second method that does not
force a prefix. It keeps seven permanent bits $c_0,c_1,x,y,z,w,e$.
For the core, $z,w$ can be padded as constants. They cannot improve
a decision because they supply no extra information and cost one
purchase. The other positions are the high context bits.

Each permanent bit is unknown, zero or one. The flag $q$ for the high
bits has three values. Zero means all observed high bits are zero,
one means their sum is odd and two means it is positive and even.
A nonzero sum excludes the guard rows. A negative answer leaves the
flag unchanged. A positive one sends $0,1,2$ to $1,2,1$ respectively.
There are $3\cdot3^7=6561$ combinations of flag and permanent readings.

Let $s$ denote the number of free high bits and $d$ the number of
free permanent bits. The remaining budget is $h=s+d-3$. At the
guarded root $s=k-3$ and $q=0$. At the core root use $q=2$ to
exclude the added rows without a parity flip. The finite computation
allows stopping, a high-bit purchase when available and any unfixed
permanent purchase. At $h=0$ the code enumerates at most eight
distinct high-bit completions. For $h=1$ each arm can attain its own
optimum with forecasts by the last-decision argument in the README.
For $h>1$ forecasts agree. A purchase is charged once for each live
arm and name pair.

The finite calculation solves through $s=15$, at most order 18. It
compares integer scores by multiplying each success by a weight
strictly greater than the largest possible total cost, then subtracting
cost. The subsequent induction compares counts and costs separately.

For each of the 6,561 combinations, consider the population and the
success count and minimum cost for each of A alone, B alone, raw and
forecasts. For each component the code proposes an expression

$$
f(s)=(as+b)2^s+cs+d_0.
$$

It multiplies all values by 8,192 so the coefficients are integers.
The second forward difference

$$
\Delta^2 f(s)=[a(s+4)+b]2^s
$$

determines the exponential part from two consecutive values of this
difference. Subtract that part to recover the affine remainder. The
checker verifies the proposals against every component at each
$s=11,\ldots,15$. Interpolation supplies candidates only.

For the proof take $s=11$ as the base. For $s\ge12$ process states
by increasing $d$. A high-bit query uses the preceding value of $s$,
and a permanent query uses the preceding value of $d$ at the same $s$.
Both are covered by induction. In this range $h>1$, so raw and
forecast controllers take a common decision across the arms at the
current step, each retaining its own continuation values.

The expressions are closed under addition and replacing $s$ by $s-1$.
The checker verifies the population identities for every query and that
the classifications as empty, singleton or larger stay valid. For each
state and information set at least one admissible action or stop attains
both proposed expressions identically. For every alternative, either
the proposed count is strictly greater everywhere on the tail, or counts
agree identically and the proposed cost is no greater. Each sign check
uses the displayed second difference. A nonnegative $a$ and a nonnegative
bracket at $s=12$ give nonnegative second differences thereafter. A
nonnegative first difference and the required strict or weak sign at
$s=12$ then suffice. All 113,724 comparisons pass these tests. This
establishes the recurrence on the whole integer tail. The last check
compares the root coefficients directly with the claimed formulas.
