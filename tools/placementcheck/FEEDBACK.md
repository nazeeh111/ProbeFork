# When should the first experiment try to reveal the installation?

[Underlying placements](README.md) · [Decision recursion](values.py) · [Witness replay](feedback.py) · [Exact policies](feedback.json)

Two arrangements of an instrument can have identical measurement laws and reward different strategies. Suppose the arrangement is unknown and stays fixed for many visits. Can the measurements teach the controller which arrangement it has? In this example **the choice of terminal feedback decides the answer**. Even after making disclosure possible, it can be optimal to ignore that opportunity when few visits remain.

This is an exploratory result on three selected training devices. The [main sample](../../experiments/placement/DATA.md) gives the controller its actual prediction tables. Here it knows both arrangements as possibilities, with equal prior probability. At each visit, draw a fresh specimen and a fresh hidden setting, independently and uniformly. No private label, actual setting or instrument-specific feature vector is disclosed. Up to three readings may be purchased per visit. A trusted evaluator supplies only the terminal success bit. The goal is the expected total number of public specimen identifications.

## Identical readings, informative verdicts

Let $N$ be the number of specimens, here 16. A strategy for a single visit is an adaptive tree $T$. Let $a,b$ count the worlds with a unique public specimen under the two arrangements respectively. Let $d$ count worlds on **either one** of the two arrangements where the transcript has a different public verdict on A and B. Put $C=a+b$ and let $M$ be the sum of the two separate optimal counts.

By the swaps, every transcript has the same probability on both arrangements. This even holds jointly with the true setting and complete response word. Thus neither repeated measurements nor feedback on success given the setting or on complete-word resolution can disclose the arrangement. For success given the setting, the number of survivors in that setting depends only on the measured readings and its word multiset. All these laws stay equal under arbitrary adaptive control across visits by induction on the previous visits.

The public verdict behaves differently. A positive public identification is a statement about corresponding names across settings. Whenever the two possible verdicts differ, the returned bit reveals the arrangement. Otherwise the posterior remains exactly uniform. Hence $T$ obtains $C/(4N)$ expected successes and reveals the arrangement with probability $d/(2N)$ on an uninformed visit.

Write $R_n$ for the least expected shortfall in successful identifications over $n$ visits compared with knowing the arrangement throughout. We have $R_0=0$ and
$$
 R_n=\min_T \left[\frac{M-C}{4N}+\left(1-\frac d{2N}\right)R_{n-1}\right].
$$
The minimum is over deterministic trees using all available tests, including the changed test. A randomized choice is an average of the same alternatives. The limit, when some tree has $d>0$ and the optima conflict, is $\min_{d>0}(M-C)/(2d)$. Indeed this is a fixed point of the recurrence. From below every alternative strictly increases the previous shortfall, so convergence to a smaller fixed point is impossible.

## Sharp bounds for two swapped pairs

Only the two ordinary twin pairs can change a public verdict. A differing leaf must have bought the changed test and hold just the two worlds belonging to one twin pair at one reading of that test. If any other world were present, the side with aligned names would also fail. Each of the two pairs has two possible readings. Thus for integers $u,v$ from 0 to 2, counting the isolated readings of the two respective pairs,
$$
 a-b=2(u-v),\qquad d=2(u+v).
$$
In particular $|a-b|\le4$ and $d+|a-b|\le8$.

Denote the separate optima by $A\ge B$, exchanging the labels if necessary. Set $\delta=A-B$, $C_0=\max_T C$ and $G=M-C_0>0$. Use an A-optimal tree, with $a=A$, and let $l=a-b$. Its pooled loss is $l-\delta$, hence
$$
 1\le G\le l-\delta\le4-\delta.
$$
Use this tree until disclosure, then optimize with the known arrangement. Because $d\ge l>0$, the resulting cumulative shortfall gives
$$
 R_n \le \frac{l-\delta}{2d}\left[1-\left(1-\frac{d}{2N}\right)^n\right]
 \le \frac{4-\delta}{8}\left[1-\left(1-\frac{2}{N}\right)^n\right].
$$
For the last inequality, replacing $d$ by $l$ increases the expression weakly by the geometric-sum formula. Both factors $(1-\delta/l)/2$ and $1-(1-l/(2N))^n$ then increase weakly in $l$ up to four.

There is also a sharp bound on the horizon at which a revealing first visit becomes worthwhile. Suppose **every** one-visit optimum has $d=0$. Then $C_0$ is even and $\delta+G=2A-C_0$ is a positive even integer. An A-optimal tree must have $d>0$, since achieving $A$ in both arrangements would contradict $G>0$. Thus $C<C_0$ and $l=2A-C>\delta+G$. The possible values force $\delta+G=2$, $l=4$, $d=4$, $C=C_0-2$.

As long as no informative first visit is preferred, the loss on $k$ visits is $kG/(4N)$. A revealing tree with parameters $(C,d)$ ties or improves on a silent optimum at the next visit exactly when $k\ge 2N(C_0-C)/(Gd)$. For the A-optimal tree the right side is $N/G$. An informative first visit is therefore optimal for some strategy with at most $\lceil N/G\rceil+1$ visits remaining. With $\lfloor N/G\rfloor+2$ visits it is strictly preferable to every silent choice. Here $N=16$, so the latest such horizons are 17 and 18. The same conclusions follow trivially if a one-visit optimum is already informative, since positive loss on the next visit breaks any disclosure tie. Once an informative first visit is strictly preferable to silence, it stays so as the horizon grows. The shortfall is increasing, and every informative alternative has smaller slope in prior shortfall than a silent one. A horizon is the number of visits **still available**, not the ordinal number of a visit in an ongoing experiment.

## Three attainable examples

The [six stored trees](feedback.json) use `[]` for a stop and `[test, zero, one]` for a purchase. Scores give $a,b,d$. The checker reconstructs attainable vectors by pairing the two arrangements' worlds by their readings and recursively choosing every possible informative action or stopping. It compares multiplicities to the full tree census and runs each witness separately on all 64 cases.

| Training fixture | $M$ | Undominated $(C,d)$ | Optimal choice before disclosure |
| --- | ---: | --- | --- |
| `train-00000` | 24 | $(20,4),(16,8)$ | $(20,4)$ always works, attaining the finite bound and limiting loss $1/2$. With just one visit $(20,0)$ ties. |
| `train-00011` | 24 | $(22,2),(20,8)$ | Use $(22,2)$ for one through seven visits remaining. Use $(20,8)$ from eight upward. |
| `train-00053` | 21 | $(20,0),(18,4)$ | Stay silent through 16 visits remaining. Tie at 17. Choose the informative tree from 18 upward. This attains both latest horizons. |

For `train-00011` the more informative tree becomes preferable at $R_{n-1}>1/6$. Until then the loss is $(1-(15/16)^n)/2$. It crosses $1/6$ between six and seven visits, so the first decision switches at eight. From there the loss approaches $1/4$. On `train-00053` the silent loss increases by $1/64$ a visit, reaching the threshold $1/4$ at 16. After switching, the loss approaches $3/8$.

Run `python -BS -m tools.placementcheck.feedback` from the repository root. The computations reuse the training measurements only. They make no claims about an agent learning these policies.
