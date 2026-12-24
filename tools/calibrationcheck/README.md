# Independent calibration checks

The audit asks whether the proposed calibration controller is Bayes optimal among **all** raw decision trees, how much a fixed batch loses, and whether that loss changes the final diagnosis. All calculations use integer likelihoods or exact fractions.

Run from the checkout with Python 3.11 or later. No optional dependencies are needed.

~~~sh
python -BS -m unittest tools.calibrationcheck.test_review
python -BS -m tools.calibrationcheck
python -BS -m tools.calibrationcheck.release
~~~

The first command runs five distinguishing cases. The other commands recompute and compare [the independent results](verified.json) and [the comparison with the release](release.json). Use `--print` on either module to emit the recomputed JSON.

The [separate note on feedback between batches](between.md) proves an exact three-specimen formula and explains why the gain changes order from four specimens on. Run its independent checks with `python -BS -m tools.calibrationcheck.between`.

## Direct comparison

[The finite search](direct.py) starts with [explicit pairs of words](../highstarts/construction.py). It uses neither the published channels nor the proposed order of readings. For orders 3 and 4 it considers every possible next informative test and the option to stop. Repeating a test or measuring a constant can be simulated by ignoring that purchase. For each trial count $r=1,2$, it uses all budgets $k$ through $k+4$ and the eight integer priors in the receipt.

The state is the set of surviving complete words on either arm. At a stop with $x,y$ survivors and prior weights $u,v$, start the next specimen with weights $ux,vy$. Each split costs the sum of the two branch errors. Minimize over actions and stops. With no specimen left, the cost is $\min(u,v)$. Divide the initial minimum by $(u+v)N^r$. Cancelling a common factor in the weights multiplies the stored cost by that same factor.

For comparison the search enumerates **all** subsets of up to the budget. It pools outcomes with identical likelihood pairs. A controller with feedback can choose the next subset after each transcript. A precommitted controller chooses an ordered pair of subsets up front. The audit exhausts these pairs at equal priors, including pairs using different subsets.

At order 3, five readings per specimen and equal priors, the exact arm errors are

| Allowed choices | One specimen | Two specimens |
|---|---:|---:|
| Precommit every batch | 23/54 | 1105/2916 |
| Choose a new batch after each specimen | 23/54 | 1102/2916 |
| Adapt inside each specimen | 23/54 | 1083/2916 |

[The diagnostic search](decision.py) separately maximizes each arm's certification count when forced to begin with each test. It also propagates all nondominated pairs of attainable counts under a *single* tree. The frontiers are $(5,5),(6,4)$ and $(7,7),(8,6)$ at orders 3 and 4. The two public trees attain these pairs. Every common first test loses at least one row on at least one arm, even granting informed continuations. Choosing the tree favoring the more probable arm attains that bound in expectation. Hence the optimal certification loss on a fresh target equals arm error divided by $N$.

## What the readings reveal

Write $Y$ for tests 3 through $k+3$ and $f$ for the three low flags. Exactly one word per $y$ is exclusive. It has $f=111$ and arm given by parity. Missing any high bit cancels these differences. Thus through $k$ raw readings both arms give identical transcript laws. A current forecast after reading $k$ high bits exposes a one-row difference for the last high bit. [The finite check](inform.py) covers all 112 such histories at orders 3 and 4. The distinction requires access to that last forecast.

At budget $k+1+j$, read all high bits and choose $j$ flags minimizing the number $m$ of compatible common words when all chosen flags are one. Every informative leaf of any alternative tree contains exactly one exclusive word, hence its sign is fixed. That leaf spends at most $j$ flag readings and has at least as many common words as the proposed symbol for that exclusive word. Send the symbol to this leaf. All remaining deficits are equal across arms, so one can pool the unused symbols and fill the deficits by a random draw independent of the arm.

The audit also applies this simulation at **every feasible prefix**. For each remaining budget compare the dominant residual experiment with any next reading followed by the dominant experiment in each child. Missing high bits take priority in the residual experiment. If a zero flag has occurred or the budget cannot cover the missing high bits, pool the entire residual. The check verifies the sign, common-mass and conservation conditions for 14,678 comparisons at order 3 and 57,592 at order 4.

## Strictness and prior odds

Let $K=2^k$. For a channel, $n_t$ counts informative outputs **per sign** having $m\ge t$. At equal priors the two-specimen arm error for predetermined channels, multiplied by $N^2$, is

$$
\tfrac12(N-K)^2+\sum_t n_t n'_t .
$$

Opposite signs add $\min(m,m')$ to the product of common masses. Summing by levels gives the dot product. With feedback, for observed mass $m$ minimize $\sum_{t=1}^m n'_t$ over second batches. [The formulas](formula.py) use successive differences of these minimum prefix sums.

For $k\ge7$ and one flag, flag 0 minimizes the precommitted product against each possible first vector. Under feedback, switch the second flag to 1 when $m=1$. The best first flag stays 0. The gain is $6/N^2$ since exactly six signals per sign have $m=1$ under flag 0. Adapting within specimens then saves another $(6K-29)/N^2$. With two flags the respective gains are zero and $(4K-28)/N^2$. The receipt gives the finite exceptions for $k=3,4,5,6$.

With two flags, $m\in\{0,1\}$. A smaller $n_1$ is always preferable. To simulate a larger $n_1$, turn as many exclusive outputs of each sign as needed into weak signals by adding one common unit to each from the pooled mass. Hence the best fixed pair can be repeated for **every prior and number of trials**, even with feedback. The check compares this conclusion with a binomial sum over the number and signs of weak signals.

**Unequal positive priors change the one-specimen conclusion.** Let $u>v>0$ be weights of majority and minority arms, $d=u-v$. A minority signal reduces the always-majority error by

$$
\frac{\max(v-dm,0)}{(u+v)N}.
$$

Every fixed flag choice has a seed signal of either sign for which its mass is positive and the adaptive mass is zero. For flags 0, 1, 2 use seed high sites $x=4,6,2$ respectively. For pairs 01, 02, 12 use $x=0,3,0$. Choose the last high bit for the desired sign. This proves a gain of at least $\min(v,d)/((u+v)N)$ already at one specimen. At order 3 with budget 5 and weights $(2,3)$ the arm errors are $97/270$ adaptive and $10/27$ fixed.

For $k\ge7$ the best single fixed flag changes at prior odds $9:5$. Let $a_t=\min(v,td)-\min(v,(t-1)d)$. Each unit of excess tail count at level $t$ adds $a_t$ to the loss in units of $1/((u+v)N)$. Subtracting the adaptive tails from the fixed tails gives losses $2a_1+a_2$ for flag 0 and $a_1+5a_2+(H+2)a_3$ for flag 1, where $H$ counts deleted sites. Flag 2 cannot improve on flag 0. If $d\le v/2$, the first two increments both equal $d$ and flag 0 wins. Above $v/2$ we have $a_3=0$, and flag 1 wins exactly when $a_1>4a_2$, equivalently $u/v>9/5$. At equality either choice works. With two flags the best fixed loss is $2a_1$.

To extend strictness, follow an optimal feedback policy and improve only on histories where a tested flag was zero on every early specimen. We may take each batch to include all high bits and the full allowance of flags. These histories preserve prior odds. They include the event $f=000$ each time, of probability at least $2/27$ per draw. Four of the 54 seed rows have these flags. Each additional slice starts with 16 such rows out of 120 and retains at least 14. Keep the final two trials for the balanced comparison, or just the last for unequal priors.

The balanced two-trial gap is at least $2/(27N)$ for both interior budgets, giving a lower bound $(2/27)^{r-1}/N$ for $r\ge2$. The unequal-prior bound is $(2/27)^{r-1}\min(v,d)/((u+v)N)$ for $r\ge1$. For $k\ge7$ the adaptive rule can agree with one fixed choice outside the seed, giving an upper bound $54r/N$ by coupling. Divide these arm-error gains by $N$ for the corresponding diagnostic gains.

## Coverage and limits

[The release comparison](release.py) checks all 168 published channels and 1,008 value rows, plus scaled and degenerate priors. It compares 2,160 public value calls in total, tests calibration histories and replays the 18 common trees, including all decision digests and purchase totals. Explicit words are used through order 9. Larger channel checks use the tail formulas. The order-17 and order-18 tree traversals use the [separate strip counter](../implicitcheck/large.py).

The finite search covers successive independent uniform draws under one unknown arm. It assumes a separate budget for each specimen, no early resolution signal and an independent diagnostic target. The public controller and tables are compared after the independent search. General orders and arbitrarily many specimens rely on the [mathematical argument](../../paper/calibration.tex).
