# One instrument can change the cost of hiding a reader's failure

This is a constructed example after examining a learned reporter. It uses the same strict matching checks as the main study. There is no additional training or population estimate. See [the executable construction](paired.py), [device descriptions and exact outcomes](evidence/conflict/paired.json) and [the reader diagnostic](CONFLICT.md).

## Result

Let $b\ge3$, $M=2^{b-1}$ and $N=3M+1$. A hidden row is uniform. The agent buys $b$ distinct tests out of $b+1$. Freeze a reader which proposes the correct set, identifies every singleton and gives a valid separator on every unresolved record. It fails on every resolved nonsingleton. This behavior is [certified directly](penalties.py) for count seed 101 through $b=4$. For larger $b$ assume this behavior as a mathematical premise.

For any deterministic adaptive experiment tree, $S$ counts rows resolved by an ideal interpreter, $P$ counts actual verified resolutions, and $I$ counts invalid submissions. Here $S=P+I$. The signed total is $R=P-I$. The two arms below have the same ideal optimum and the same maximum possible number of verified resolutions. Only one detector differs. Their distributions on any subset of at most $b-1$ tests agree, even after conditioning on the size of the final equivalence class. Yet **maximizing signed reward can force a difference in available resolution approaching the entire population**.

| Quantity in rows | A | B |
|---|---:|---:|
| Maximum $S$ | $3M-1$ | $3M-1$ |
| Maximum $P$ | $M$ | $M$ |
| $S$ when maximizing $P$ | $3M-2$ | $3M-2$ |
| Maximum $R$ | $1$ | $2-M$ |
| $S$ when maximizing $R$ | $1$ | $3M-2$ |
| $P$ when maximizing $R$ | $1$ | $M$ |

A policy optimizing signed reward does better on A while exposing fewer valid conclusions. The availability difference divided by $N$ is $(3M-3)/(3M+1)$. This is a property of the **objectives** with this fixed reader. The deployed joint actor itself buys all the ordinary coordinates on the two finite examples, attaining maximum availability on both. It does not reach either signed optimum.

## Apparatus

Use $b$ ordinary tests reading a $(b-1)$-bit word $y$ and a bit $z$. For every $y$ include one row with $z=0$ and two with $z=1$. These are the regular rows. Add one extra row at $y=0,z=0$. Let $a$ be the parity of $y$. The interchangeable extra measurement reads

* **A** returns $a$ on regular rows and one on the extra row.
* **B** returns $a\mathbin{\oplus}z$ on regular rows and one on the extra row.

Both refinements split the two candidates at $y=0,z=0$. All other blocks stay the same. The multiplicity-two classes are exactly the regular pairs with $z=1$. The two detectors agree on all singleton rows. On the paired rows, knowledge of at most $b-2$ ordinary coordinates leaves at least one bit of $y$ free. Thus each detector is balanced after conditioning on any such readings, and all joint distributions through order $b-1$ coincide. The $b$-test marginal involving all bits of $y$ and the new test distinguishes A from B.

A resolution-preserving control returns the low bit of $y$ XOR $z$, with the answer changed to one at $y=2,z=0$. This is constant on every original class and has $3M/2+1$ positive rows, matching both A and B. No initial column is constant or equal to another up to polarity.

## Exact attainable sets

Every full-budget path omits a single test. In B the regular code has a parity check involving all $b+1$ tests. Any $b$ coordinates uniquely determine the regular word. Every path for the extra row coincides with one regular class, and no other class can be left unresolved. If this class has one member the resulting triple is

$$
(S,P,I)=(3M-1,M-1,2M).
$$

If it has two members the triple is $(3M-2,M,2M-2)$. Omitting the new test realizes the former. Omitting $z$ realizes the latter.

In A, let $k$ be the number of regular pairs with $z=1$ that the experiment resolves. The only way such a pair remains unresolved is to omit $z$. Then its companion with the same $y$ and $z=0$ follows the same path. Exactly $k$ of the regular singletons have paths measuring $z$.

Let $e=1$ if the extra row is isolated, otherwise $e=0$. If its path uses $z$, the remaining observations determine a unique $y$ on regular rows. It therefore shares its leaf with one regular singleton and $k\ge1$. If it omits $z$, its observations violate the regular parity check, and the extra row is isolated. Flipping the last answer on this path restores parity. This sibling leaf contains both values of $z$, so at least one regular pair remains unresolved and $k\le M-1$. In all,

$$
(S,P,I)=(3k+2e-1,\ k+2e-1,\ 2k),\qquad
e\in\{0,1\},\qquad 1-e\le k\le M-e.
$$

Every such triple is possible. First read $y$. Buy $z$ on any $k$ chosen words, including $y=0$ exactly when $e=0$. Buy A elsewhere. Some final purchases are redundant, as allowed by this protocol. [A separate construction](CONFLICT.md) shows conflict under a requirement that every measurement split the current survivors.

The table follows by optimizing over these two finite sets. Randomizing over trees gives convex combinations and cannot improve a linear maximum. For a penalty $\lambda>0$, the score $P-\lambda I$ on A is $(1-2\lambda)k+2e-1$. For $\lambda>1/2$ the only optimal triple has $k=0,e=1$. For $\lambda<1/2$ every optimizer achieves $P=M,S=3M-2$ on both arms. At equality A permits the full range of $k$ with $e=1$. Changing the penalty can restore the verified count here. No strictly positive penalty can generally preserve all available evidence, as the [five-row example](CONFLICT.md) demonstrates.

## Independent checks

For budgets three and four the study compiles the same tables to distinct stuck-wire hypotheses and equal-area positive masks. The optical construction temporarily adds a spare bit distinguishing the second member of every duplicated response class. The resulting masks are physically different, and the detector for that bit is **absent** from the purchased menu. A universal finite construction can use a grating and the same omitted detector. Duplicate code words therefore need not correspond to physically identical objects.

The released script checks strict matching with the package validator, all joint histograms through order $b$, all attainable triples, constructive policies, three optimal-value calculations, Icarus Verilog and a displacement-based optical replay. It also compares the trained actor through both simulators using the trusted driver on every row. The examples use intentionally designed inputs. The available probes, reader errors and number of rows constrain the conclusion. They do not measure the frequency of this phenomenon in the random test population.
