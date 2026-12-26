# How many extra names are needed for maximal transfer loss?

[Capacity theorem and constructions](CAPACITY.md) · [Distance filter](../../probefork/generate.py) · [Exact examples](exact.json)

For a budget of $h\ge3$ binary measurements, **four names beyond
the $2^h$ available leaves are necessary and sufficient** to attain the
maximal loss $2^{h+1}-4$ under the four-position distance filter.
The loss allows the best public choice among all assisted optima.
The generator applies the filter during candidate search. The broader
`Family.check` contract alone does not impose it.

## A bound for every tree

Use the [two-setting model](CAPACITY.md). Out of $2N$ equally likely
worlds, write $S(T)$ for the number of public identifications and
$A(T)$ for the number of identifications if the setting is revealed at
the end. Let $D$ be the number of aligned names, whose readings agree
on the configurable test $e$. The other $R=N-D$ names reverse.
For every deterministic tree, even with early stopping,

$$
 S(T)\ \ge\ 2\max\left\{0,\ D-\left\lfloor
       \frac{2N-A(T)}2\right\rfloor\right\}.
$$

Both copies of an aligned name arrive at the same leaf. If that leaf
fails publicly, at least one setting there has two or more worlds.
When both settings fail, charge both copies of each aligned name to
the assisted failures. When just one setting fails, the other has
room for only one aligned name. Charge two worlds of the failing
setting to that name. These charges are disjoint. Thus each aligned
name lost publicly uses at least two assisted failure worlds. Every
remaining aligned name contributes two public successes.

Write $A^*,S^*$ for the separate maxima and $\delta=A^*-S^*$.
For **every** assisted maximizer $T$ the bound implies

$$
 S^*-S(T)\ \le\ 2R-\delta-(A^*\bmod 2).
$$

In particular a strict difference between the optima reduces the
ceiling on transfer loss from $2R$ to at most $2R-1$.

## Exact onset under a distance filter

Take $h\ge3$, $K=2^h$ and $N=K+r$ with $r>0$. Suppose the two
versions of $e$ have equal positive totals. Impose distance at least
$d$ positions under either choice of polarity, so $\min(D,R)\ge d$.

Among all assisted maximizers take the greatest public count $S_A$.
For every integer $4\le d\le K$, the smallest excess $r$ permitting

$$
 S^*-S_A=2K-4
$$

is **exactly $d$**. The same threshold applies if we demand this loss
for every assisted maximizer.

To prove necessity, equal optima would give $S_A=S^*$, so $\delta\ge1$.
The bound above implies $2K-4\le2R-1$, hence $R\ge K-1$.
Equal totals require equally many reversals each way. Thus $R$ is
even and $R\ge K$. It follows that $r=N-K\ge D\ge d$.

For sufficiency take $r=d$ in the
[attaining constructions](CAPACITY.md). At budget three the eight
reversed rows are retained and all other rows are aligned.
At every larger budget the $K$ rows indexed by $(t,y,i)$ reverse and
the $r$ additional names are aligned. Thus $R=K$, $D=d$ and the
filter passes. The constructions also meet the matched-table
conditions, give $A^*=2K-3$ and $S^*=2K-4$, and transfer zero wins
from every assisted optimum.

## Consequences at distance four

Equal totals force $D\equiv r\pmod 2$. The displayed bound gives
the following ceilings whenever the filtered class is nonempty.
They apply to the best public choice among assisted maximizers and,
under strict inequality between the optima, to every such choice.

| Extra names $r$ | Minimum $D$ from parity and distance | Upper bound on lost worlds |
| ---: | ---: | ---: |
| 1 | 5 | $2K-9$ |
| 2 | 4 | $2K-5$ |
| 3 | 5 | $2K-5$ |

These three ceilings need not be sharp. The exact onset concerns
response tables and allows tied complete words. For $8\le d\le K$
the attaining examples at $r=d$ also have distinct complete words
within each setting. No claim about the frequency of these tables
in a particular generator follows.

When the optima tie, the argument needs access to a public maximizer
among the assisted optima. It gives no such guarantee if we first
restrict to the cheapest assisted optima. The bound for individual
trees remains valid for any tie rule.

## Reproduce the first attaining case

For $h=3$ and $d=4$, run this from the repository root. The public
and assisted counts are 12 and 13 out of 24. The entire range of
public counts over assisted optimizers is zero.

~~~python
from tools.readergap.examples import capacity
from tools.readergap.prices import calculate, validate

columns = capacity(3, 4)
validate(12, columns, False)
reversed_count = (columns[-3] ^ columns[-2]).bit_count()
assert (reversed_count, 12 - reversed_count) == (8, 4)
scores = calculate(12, columns, 3)
assert scores["public"][0] == 12 and scores["assisted"][0] == 13
assert scores["transferred"] == [0, 0]
~~~
