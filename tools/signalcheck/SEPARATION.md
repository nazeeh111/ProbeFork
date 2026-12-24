# How far apart can the costs of two equally reliable signals be?

At any fixed total variation $0\le\lambda<1$ the largest possible
difference in expected purchases between a flip and an erasure is
**$\lambda/2$ per trial**. The two policies certify the same optimal
fraction. At strength one both channels give a perfect answer and the
difference is zero.

The result assumes two equiprobable settings, the same number $N$ of
uniform names per setting, distinct full words within each table and
equal labeled counts through $k$. The controller may stop early. It
gets the [one noisy answer](README.md) before its last purchase at
budget $k+1$. Maximizing the expected number certified takes priority
over minimizing purchases. The reader knows the true setting.

For sharpness it suffices to change a single test on an arbitrarily
small fraction of names. The two tables in this example have different
fixed profiles and different named diagnoses at order $k+1$.
[When every fixed batch agrees](NAMED.md), the bound remains
a sharp supremum for every $k\ge2$ and cannot be attained at
positive imperfect strength. The case $k=1$ has a smaller maximum.

## Upper bound

By the [two-parameter calculation](COSTS.md#all-finite-channels-on-the-same-bit),
a given count-optimal prefix saves $n\lambda$ purchases with erasure
at each one-sided history of size $n$ per setting. Distinct histories
in that prefix partition the names in each setting, including early
stops. The sizes of the one-sided histories therefore sum to at most
$N$. The flip can use the same prefix as the cheapest optimal erasure
policy, so its extra cost is at most $N\lambda$ over $2N$ trials.
The erasure can always do at least as well on cost.

## Example at every order

Fix $k\ge1$, $d\ge3$, $n=2^d$. The names are all triples $(c,p,r)$
with $k-1$ context bits $c$, one bit $p$, and $d$ data bits $r$.
Thus $N=2^k n$. Write $U$ for the all-ones data word. Choose two
disjoint complementary pairs $a,\bar a$ and $b,\bar b$ outside
$\{0,U\}$. The tests read the bits of $c,r$ and three further bits
$x,y,e$. The table specifies which $r$ yield a one.

| $p$ | $x$ | $y$ |
| ---: | --- | --- |
| 0 | $\{0\}$ | $\{0,a,\bar a,b,\bar b\}$ |
| 1 | $\{0,a,\bar a,U\}$ | $\{0,U\}$ |

Only $e$ changes. Set

$$
e_A=p\oplus\operatorname{parity}(c),\qquad
e_B=e_A\oplus [r=U].
$$

Both complete words determine the name in their own setting. Exactly
$2^k$ names change, a fraction $1/n$. Call the tests $c,e$ the $k$
shares. If a batch misses $e$, its answers are unchanged. If it
contains $e$ but misses a context bit, toggle that omitted bit when
$r=U$ to pair up the answers. The full set of shares itself has
$n$ names per outcome on each arm. This proves the labeled match
through order $k$.

### A successful path needs all shares

With two shares unread there is always a competitor. If both are
context bits, flip both. If one is $e$, flip the other bit. With
exactly one share unread the surviving names before data measurements
are in bijection with all pairs $(p,r)$, since the missing share
absorbs any parity constraint. Only two measurements among $x,y,r$
can be made. None can isolate a name, even together.

* Two data bits have $n/2$ names at each answer pair.
* Against any data bit the five $x$ positives split into two and
  three. The seven $y$ positives split into three and four. Each
  complementary count is at least $n-4\ge4$.
* The four $(x,y)$ cell sizes are $3,2,4,2n-9$ in the order
  $11,10,01,00$.

With all shares known, let $s=e\oplus\operatorname{parity}(c)$.
Each data word occurs once per setting, so a data bit cannot isolate
a name. The remaining counts are

| $s$ | $(x,y)$ one-counts on A | $(x,y)$ one-counts on B | Only productive choice |
| ---: | --- | --- | --- |
| 0 | $(1,5)$ | $(2,6)$ | $x$ on A |
| 1 | $(4,2)$ | $(3,1)$ | $y$ on B |

In particular no permutation and independent polarity flips relate
the tables. Test $x$ has a unique minority count $5\cdot2^{k-1}$
and so must map to itself. A has a successful size-$(k+1)$ batch
containing $x$. B has none.

### Why both channels must start with all shares

Each of the $2^k$ share words permits a success on at most one
arm and one name. All are earned by buying the shares first and
then using the productive choice. A policy using a data test, $x$,
or $y$ before all shares are read has a first such decision. Both
values of $s$ are still possible because every share word occurs.
The choice is useless for at least one of them, and every success
requires all shares. The policy therefore loses at least one possible
success. An earlier stop also sacrifices a success. This forces the
first $k$ purchases on every path of any count-optimal policy.

The optimal success probability is $1/(2n)$ at every strength. Each
last decision is one-sided. With $\eta$ as in the channel calculation
the minimum expected purchases are $k+1-\eta/2$. This attains the
upper bound simultaneously at all imperfect strengths. As $d$ grows
the success probability and the fraction of changed names go to zero,
whereas the cost gap stays fixed for a fixed $0<\lambda<1$.

## Reproduce

From the repository root run

```sh
python -BS -m tools.signalcheck.extreme
python -BS -m tools.signalcheck.extreme --compare
```

The [finite checker](extreme.py) constructs both tables, tests every
labeled projection through $k$, finds all size-$(k+1)$ subsets with
singletons, and optimizes over all unused tests and stops. The optional
comparison then checks the package's exact count curve and both
charges at five strengths. It covers orders one through five with
$d=3$ and repeats order two at $d=5$. At $k=3,d=3$ and strength
$1/2$ the two policies earn eight successes in 128 trials. Flips
cost 512 measurements and erasures cost 480.
