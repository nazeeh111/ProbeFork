# Equal fixed designs can require different evidence weights

This is a separate finite construction from [the pair with the larger gap](THRESHOLDS.md). Here **every indexed batch profile matches**, even if we record the sizes of all full equivalence classes in each outcome cell. The two instruments can still disagree about which experimental tree is optimal. This retrospective example was found by a finite search and then independently checked by [enumeration](profiled.py).

Let the reader succeed on singletons and inconclusive histories but fail on all conclusive ties. At budget $b\ge3$ put $s=2^{b-3}$. There are $16s$ rows and $b+2$ measurements. One measurement changes. Both versions refine the old partition in exactly the same way. Labeled laws agree through order $b-1$, even after conditioning on full class size.

For a policy let $c$ be the number of conclusive rows and $p$ the number of actual certificates. The signed total is $r=2p-c$. In either arm, the adaptive maxima of $c$, $p$ and $r$ are $8s$, $5s$ and $5s$ respectively. Yet the maximum of $r+\lambda c$ divided by $s$ is

$$
\max\{5+5\lambda,\ 3+7\lambda,\ u+8\lambda\},
\qquad u_A=0,\quad u_B=-4,\quad \lambda\ge0.
$$

The common shift $-\lambda N$ has been dropped. Thus the strict thresholds are **3 and 7**. The table gives the optimal counts divided by $s$ on each open interval.

| Weight | A conclusive | A certified | B conclusive | B certified |
|---|---:|---:|---:|---:|
| $0\le\lambda<1$ | 5 | 5 | 5 | 5 |
| $1<\lambda<3$ | 7 | 5 | 7 | 5 |
| $3<\lambda<7$ | 8 | 4 | 7 | 5 |
| $\lambda>7$ | 8 | 4 | 8 | 2 |

At the endpoints the corresponding neighboring optima can tie. This is an exact decision problem with a fixed reader. The learned selector need not attain any of these optima.

## Five measurements

Take the five bits of these integers as the responses on A, starting at bit zero.

~~~text
0, 5, 6, 3, 8, 10, 21, 17, 13, 13, 9, 9, 14, 14, 12, 12
~~~

Flip bit zero on just the first four rows for B. The changing detector splits the old class containing words 12 and 13 into the same two pairs in both instruments. An optional resolution-preserving control reports bit one XOR bit two. All three readings have eight ones.

The changing rows exchange even and odd parity on the three low bits. Every projection missing one of those bits agrees with outcome labels. For a projection including all three, group the low-bit values in pairs. The common part at the two members of a pair contains identical multisets of high bits and class sizes.

| Low bits as integers | High bits as integers and class sizes at either member |
|---|---|
| 0, 2 | (1, 1) |
| 5, 1 | (1, 2), (2, 1) |
| 6, 4 | (1, 2) |
| 3, 7 | Empty |

Exactly one member of each pair gets the additional singleton at high bits zero, and switching arms exchanges that member. This preserves every fixed profile. The identity of the outcome labels matters when choosing the next experiment.

For the finite check, an unresolved or empty stop earns $(0,0)$, and a closed cell of size $d$ earns $(d,\mathbf 1_{d=1})$. At each unused test take all pairwise sums from its two children, keeping the multiplicity of each value. This checks $1+5(1+4(1+3)^2)^2=21{,}126$ ordered tree encodings including stops and arbitrary choices on impossible branches. The checker additionally enumerates the 6,480 encodings that must run to the full depth. The main claim permits early stopping.

Both arms attain $(c,p)=(5,5),(7,5)$. No policy exceeds $p=5$ or $c=8$. At $c=8$ the largest $p$ is four on A and two on B. For $c\le7$ the two lower lines suffice since $p\le\min(c,5)$. The open-interval counts follow.

## Any larger budget

Take the parity lift from [the paper](../../paper/theory.tex). Append $d=b-3$ independent bits $z$ to each seed row in every possible way. Replace the detector by its XOR with their parity. The $d$ new tests and the masked detector are the shares. A projection missing any share is uniform in its observed shares conditional on each seed row and the other tests. A projection including all shares recovers both the detector and $z$. Full classes keep their sizes, and the claimed matches follow.

Reading $z$ first and then following a seed policy gives the lower bound. Conversely, simulate a lifted tree on a seed instrument. Supply independent fair bits for the first $d$ requested shares. A request for the final share costs a seed detector purchase and is answered by parity. Each ordinary test costs one seed purchase. Stop before exceeding three purchases on the seed.

A conclusive lifted path must buy at least $d$ shares. Fewer leave two or more possibilities for $z$, even given the seed row. Thus no successful path can be truncated in the simulation. Every seed row consistent with the paid answers has a compatible extension on such a path. Therefore a conclusive path maps to a conclusive seed path of the same full class size. Any extra conclusions in the simulation can only increase $p$, $c$ and, for $\lambda\ge1$, $r+\lambda c$. Average over the fair simulation bits to obtain the upper bound. For $0\le\lambda<1$ the utility is at most $(1+\lambda)p$, achieved by the lift of $(5,5)$.

## Reproduce

~~~sh
python -BS -m tools.creditcheck.profiled
python -BS -m tools.creditcheck.devices --profiled --example circuit > family.json
python -BS -m probefork solve family.json --budget 3
python -BS -m probefork solve family.json --budget 3 --arm right
~~~

The compiler puts the changing detector last. Both devices have the same ideal optimum of eight on the five-test seed.
## The same kind of separation at the training dimensions

Take the seven bits of the following integers as the answers on A. Again flip bit zero on only the first four for B.

~~~text
0, 5, 6, 3, 104, 105, 118, 114, 32, 32, 33, 33, 67, 67, 71, 71
~~~

Both refinements split the pair 104 and 105, and the old four-row tie consisting of two copies each of 32 and 33. The low triples now pair as $(0,1),(6,2),(3,7),(5,4)$. Within each pair the unchanged classes have the same high-bit words and sizes. Class-size stratified laws agree through order two. The complement of bit two XOR bit three gives a resolution-preserving control. Each detector has nine positive readings.

At budget three, every one of the 128 fixed profiles agrees. The free-stopping check covers 329,624 ordered encodings. Both arms attain $(6,6)$ and $(8,6)$ and no tree exceeds $p=6$ or $c=9$. At $c=9$ the largest $p$ is one on A and three on B. Thus

$$
\max_\pi (r+\lambda c)=\max\{6+6\lambda,\ 4+8\lambda,\ u+9\lambda\},
\qquad u_A=-7,\quad u_B=-3.
$$

These thresholds are **11 and 7**. The same argument with the parity lift scales the counts and utilities without changing those thresholds. The code also checks the 157,500 mandatory-depth encodings at the seed.

~~~sh
python -BS -m tools.creditcheck.devices --wide --example optics > wide.json
python -BS -m probefork solve wide.json --budget 3
python -BS -m probefork solve wide.json --budget 3 --arm right
~~~

Both optimal counts with the ideal reader are nine. The [other seven-test example](THRESHOLDS.md) with thresholds 15 and 7 uses a different pair of instruments.
