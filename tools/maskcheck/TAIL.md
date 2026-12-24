# Success and cost at arbitrary order

The [integer checker](tags.py) treats every allowed order of purchases
for the routing and balance families. The first objective is to maximize
certified names. The second is to minimize the total number of purchases
at that maximum. Both totals sum over all $2N$ setting and name pairs,
including failures in the cost.

## Results

Put $L=2^{k-1}$. In routing the mask attains the count and cost of known
access. In balance it has the same count and cost as raw access. In both
families disclosing counts attains known access. The following formulas
hold at $k\ge5$.

| Instrument | $N$ | Raw successes | Raw purchases | Known successes | Known purchases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routing | $4L$ | $4L$ | $L(4k+10)$ | $8L$ | $2N(k+1)$ |
| Guarded routing | $4L+8$ | $4L+16$ | $L(4k+14)+4k+76$ | $8L-6$ | $2N(k+1)-2$ |
| Balance | $8L$ | $2L$ | $2L(k+10)$ | $4L$ | $2N(k+1)$ |
| Guarded balance | $8L+8$ | $2L+16$ | $2L(k+19)+84$ | $4L+2$ | $2N(k+1)-36$ |

The unguarded formulas also hold at orders 3 and 4. Each remaining
guarded value is given here as successes and purchases.

| Family | $k$ | Raw | Known |
| --- | ---: | ---: | ---: |
| Routing | 3 | 24, 164 | 26, 190 |
| Routing | 4 | 44, 352 | 58, 398 |
| Balance | 3 | 16, 192 | 18, 296 |
| Balance | 4 | 28, 468 | 34, 684 |

A separate optimum for routing is derived by a [decision-tree
argument](../forecastcheck/COSTS.md). The certificate below covers both
families. It does not assume a fixed opening.

## Smaller state space

Seven permanent positions suffice. They are the four payload and flag
positions, the two lowest context bits and $e$. For the core, unused
flags are constant zero. Deleting such a flag leaves every survivor set
unchanged. The other $k-3$ context bits are exchangeable high tags and
all guard names have these tags zero.

A state records which permanent bits have been bought, their readings
and whether all high tags read so far are zero. Any positive tag excludes
the guards. Its parity effect is absorbed by reversing the representation
of $e$, including the remembered reading if $e$ was already bought.
Let $h$ be the number of high tags still free and $u$ the number of
measured permanent bits. The remaining budget is $h+4-u$.

Use the order-three population to find the survivor counts $a,b$ in
the core on each side before introducing free high tags. Let $g$ count
the guard names if still possible and zero otherwise. At $h=0$ the
counts are $g+a,g+b$. For $h>0$ each side has

$$
g+(a+b)2^{h-1}
$$

survivors, by the equal number of even and odd completions. All core
words are distinct. A state gives one immediate success on a side
exactly when that count is one. Empty states reduce to zeros.

At each state the solver compares stopping, each unused permanent
position and a representative free tag when present. The two outcomes
of a tag query move to level $h-1$. A positive outcome also removes
guards and reverses $e$. A permanent query stays at level $h$ and fixes
one more permanent position. At each action the two child counts add,
as do their costs plus one charge per available name.

The four objectives stored at each state are raw, one intermediate
channel and the two known settings. For routing use the informative
mask. Its equal value to known access at the root sandwiches counts
between them. For balance verify directly that all masks agree and
use the count channel. A disclosure, when present, occurs only at
the final decision. It replaces the intermediate value by the sum of
the two known values.

## Integer certificate on the entire tail

Explicitly solve $h=0,\ldots,8$. For $h\ge4$ the form of the stop action
is stable. A state with $a+b>0$ has at least eight names per setting,
and otherwise the population is exactly $g$. For $h\ge5$ every state
has at least two purchases left, so there is no current disclosure.
Children still use their own continuation values.

The checker proposes each success and negative-cost component in the
space of functions

$$
f(j)=(Aj+B)2^j+Cj+D .
$$

Four consecutive values determine such a function uniquely. The
characteristic polynomial $(X-1)^2(X-2)^2$ gives the recurrence with
coefficients $6,-13,12,-4$ in descending lag order. The values at
$h=4,\ldots,8$ must satisfy it. This supplies a candidate and checks
one additional level. It is the subsequent Bellman comparison that
certifies the tail.

Use induction from $h=4$. Within a level, process the permanent states
from more fixed bits to fewer. For every allowed action at $h\ge5$,
all child values can now be taken from the proposed formulas. Every
action component therefore belongs to the same function space, which
is closed under addition and translation. The population charge and
the stop component also belong. Compare the proposed value with the
action at $j=h-5$. Four samples give the exact difference in that
space at $j=0,1,2,3$.

The forward differences obey

$$
\Delta^2 f(j)=(Aj+4A+B)2^j,\qquad
\Delta^3 f(0)-\Delta^2 f(0)=2A.
$$

Checking $f(0),\Delta f(0),\Delta^2 f(0)$ and $2A$ nonnegative suffices
for nonnegativity on every integer $j\ge0$. For a success advantage
which is not identically zero the checker further requires strict
advantage at zero, or strict advantage at one and nonnegative cost
advantage at zero. Monotonicity handles later indices. With identically
equal success the same sign check applies to the negative-cost advantage.
At least one action must attain both proposed values identically.

This verifies 38,672 action comparisons over 2,040 states per level
for routing and 49,864 over 2,696 for balance. The candidate and the
root formulas agree through the sampled tail levels, so uniqueness
extends the display to all orders. All inequalities use integer
arithmetic. Two adverse controls fit the finite samples while failing
the tail comparison for success or for cost.

## What the public controller pays

The [controller](../../probefork/feedback.py) prescribes $k-6$ high
tag purchases at $k\ge6$. This achieves maximum success for both
families. The cost can be higher than the unrestricted minimum.
Write $P=2^{k-6}$. At the all-zero prefix the residual is order six
with the original guard flag. At the other $P-1$ prefixes it is order
six on the core. The total is therefore the sum of the $P$ residual
costs plus $2N(k-6)$.

At order seven, the routing raw surcharge is 256 on the core and 140
with guards. In balance, raw and mask both pay 896 extra on the core
and 336 with guards. For example, the guarded balance controller uses
3,748 purchases against the unrestricted minimum of 3,412. Every
other surcharge at this order is zero. The package verifier uses these
values when replaying all four views.
