# How many measurements must be available?

[Reset experiment](../../docs/retest.md) · [Main proof](../../article/width.tex) · [Population lower bound](../../article/population.tex) · [Finite optima](../resetlp/README.md) · [Exact polynomial construction](finite.md) · [Checked counts](receipt.json)

**A large advantage from adapting does not require a separate test for every specimen.** Even when the best fixed guess is as accurate as the best adaptive guess, a policy can prove which setup was installed exponentially more often than a fixed list. The number of available tests can grow linearly with the purchase budget. The number of possible specimens has to grow exponentially.

## A concrete instrument

Let the budget be $b=D+2$. The first two readings come from the uncertain sensor. If they disagree, there is enough money to buy $D$ ordinary tests. At each step after the first ordinary query, its previous answer picks which of two tests to buy. An address has $D-1$ bits. All genuine targets give a final one. For each address there are also specimens with exactly one required reading changed. On such a rival the change sends every subsequent query to a test with the opposite response. The last answer is zero. Skip a single required reading and one such rival agrees with the entire record.

The [construction](linear.py) uses $2D-1$ ordinary tests plus the uncertain sensor. At a smaller budget a correct guess can already beat chance but no proof is possible. At the stated budget a list can include one complete address. The adaptive tree includes them all.

| Purchases | Ordinary tests | Names | Adaptive proof | Fixed proof | Best guess accuracy for either class |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 7 | 100 | 4/25 | 1/50 | 81/100 |
| 7 | 9 | 244 | 10/61 | 5/488 | 803/976 |

These are exact optimizations over measurement choices, worlds and possible reset observations. The best list for proof can have lower guessing accuracy than the best list for guessing. One adaptive policy achieves both maxima. The [earlier flags example](../../docs/retest.md) delays any improvement in guessing for several additional purchases. These are different examples.

## The smallest leading coefficient

For a finite menu with the same complete reading law under frozen calibration, let $A_b$ and $F_b$ be the largest proof probabilities of a tree and a fixed list. Set $n_D=2^{D-1}$ and require $F_b>0$. If $A_b/(n_D F_b)$ stays bounded away from zero, the number of ordinary tests divided by $D$ has lower limit at least the root $\alpha>1$ of

$$
\alpha\log_2\alpha-(\alpha-1)\log_2(\alpha-1)=1.
$$

The value is about 1.293815. A sequence of matched instruments attains this limiting width coefficient and the [largest asymptotic normalized ratio](../retestbound/README.md) of 1.15137396128… simultaneously. Its adaptive proof probability is at least 1/12. This concerns the leading term as the budget grows. It gives no prescription to provision exactly 1.294 tests per purchase at small budgets.

The [block design](blocks.py) stores the preceding answers in the **set of tests chosen next**. The subsets may overlap. Assigning zeros to arbitrary unused positions can let a wrong path rejoin the intended one. To prevent that, the program fills unused bits before the experiment by minimizing the expected number of recoveries one bit at a time. A wrong final block changes which private tests are used at the end of the experiment. The suffix of recent answers keeps a wrong branch from recovering.

The theoretical sequence uses $O(D2^D)$ names. Attaining the exact finite optimum at each budget is more demanding. The [counting argument](../../article/population.tex) applies to near optima. The [stronger exact bound](../../article/saturation.tex) requires $2^{5D/4-O(\log D)}$ names for exact maximizers, with any number of available tests. Conversely, [some exact maximizer](../../article/specimens.tex) uses only $2^{O(D)}$ names. The leading exponent remains open. The [separate finite construction](finite.md) bounds the number of ordinary tests for exact maximizers while allowing large populations.

## Reproduce

Run from the repository root with Python 3.11 or later. These computations need only the standard library. Add `--devices` to the first command for a second field calculation and gate-level replay using Icarus Verilog. On the second command, `--devices` additionally compiles the 824-name circuit and replays it in Python. This optional check takes much longer than the integer calculations.

~~~sh
python -BS -m tools.compactreset.linear
python -BS -m tools.compactreset
python -BS -m tools.compactreset.translation
python -BS -m tools.compactreset.finite
python -BS -m tools.compactreset.population
~~~

- [Linear menus](linear.py) checks all addresses, rivals and matching constraints for depths four through ten. The [integer solver](../resetcheck/solver.py) searches all trees and lists through the two displayed budgets. The 100-name case also checks serialized circuits and gratings.
- [Block replay](__main__.py) constructs all 824 names of a two-depth example. The ordinary proof optimizer receives raw answers and setting pairs, with the path labels removed. At budget six the optimal probabilities are 18/103 adaptive and 2/103 fixed. A separate example has 59,400 names and 384 addresses. Of the 73,536 pairs of addresses, exactly 64 can share a fixed list within budget. The replay also checks all final subtrees through four spare purchases.
- For larger depths 13, 26 and 57, the script tests selected addresses without expanding the population. It traverses every designated tree after each single required-bit change on each drawn address. All 20,992 such checks rejected the altered path. The small explicit subsets use a finite separation bound based on the number of earlier flips. The [large size estimates](resources.py) calculate sufficient pool counts by binomial sums and bound normalized performance by rational arithmetic. They are not runs on populations of that size.
- [Translated packs](translation.py) checks the pack choice for every even size through 1,024, all translations through 256 terminal parents on unequal integer weights, the finite saturation inequalities from 96 to 20,000 and the common multiple lower bound through 2,048. The argument itself is asymptotic.
- [Path sharing](finite.py) checks combinatorial counts and exhibits a concrete failure of zero fill when two tree nodes use the same test. Its existence proof does not require constructing every color assignment.
- [Population checks](population.py) independently verify both certificate files and require the 24 specified budgets. They check all 272 coordinates fixed by the proof and test when different depths can occur in tight constraints. For $D=5$ the address experiment replaces 1,024 possible bit strings with the 512 having even parity. All 15 affordable packings keep their original probabilities. Of 10,417 subsets of path positions, 8,128 need a rival. The reduced construction retains one in every case. The script also checks joint uniformity by exact binary ranks at $D=10,15,20$.

All rates here refer to designed finite populations under the two-setting model. None measures performance of a trained neural policy.
