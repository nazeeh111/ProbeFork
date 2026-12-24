# Can both instruments certify the same case?

If an instrument is replaced, aggregate reliability can stay unchanged while the set of well-served cases changes. Give each version its own budget, run each on the same hidden case, and require two verified conclusions. Neither controller sees the other's readings. This differs from [sharing a deadline between independent devices](shared-budget.md).

## Try a finite example

~~~python
from probefork import JointOracle, SuccessSets, Table

local = Table(8, (63, 64, 3, 243, 234))
p = Table(8, (63, 64, 3, 243, 233))
q = Table(8, (63, 64, 3, 243, 230))
frontier = SuccessSets(local)
assert sorted(frontier.frontier(3)) == [31, 79, 215, 221]
for changed in (p, q):
    both = JointOracle(local, changed)
    v = both.value(3)
    assert v.both == 6
    print(v.common, v.total)
~~~

The solver sees both tables in **common physical row order** and designs two local trees. A set of rows certified by one tree can be represented as an integer, with bit $i$ marking row $i$. At a split, combine any two attainable child sets by union. Keep only sets maximal under inclusion. Adding successes can never hurt either objective below. The number of sets may still grow exponentially.

- `value(b)` maximizes the intersection, then the sum of the two success counts.
- `value(b, first="total")` finds the largest intersection achievable while each arm attains its own optimum.
- `policies(b)` returns two callables for deployment. Each accepts just its own observation.

## What if the correspondence is unknown?

Now remove all shared case identifiers. Both instruments expose the same local response table `local`. One world P swaps names 0 and 1 on the second instrument. Another world Q swaps names 2 and 3 there. These cases were indistinguishable before adding the fifth reading. Each version has eight distinct full words, and each of the 32 fixed subsets identifies **the same physical cases** across all versions. Exchanging two names is deliberately excluded from the primary generator.

Even seeing complete words for an arbitrary number of independent single-instrument draws leaves the worlds equally plausible under an equal prior. Their distributions coincide. With three readings each, 49 success sets are possible for a local deterministic policy. The four maximal sets are listed above. For a pair of chosen sets $S,T$, count $|S\cap\pi^{-1}(T)|$ under each possible correspondence $\pi$.

| Local rule used twice | P | Q |
|---|---:|---:|
| Set 215 | 6/8 | 5/8 |
| Set 221 | 5/8 | 6/8 |
| Choose either rule with equal probability before deployment | 11/16 | 11/16 |
| Know the correspondence at design time | 6/8 | 6/8 |

Even allowing different rules for each instrument, the maximum sum across worlds is eleven. This makes the coin flip optimal both for the equal prior and for the worst world. It requires no communication after deployment.

A paired training draw can reveal the world. Buy detectors 2, 3 and 4 on both copies of the same case. Tests 2 and 3 distinguish the two affected groups from one another and from the unaffected cases. Agreement on 4 then settles which world applies on any affected case. For the other four rows even the paired full words coincide between worlds. Consequently, after $n$ uniform independent paired draws the exact best probability of joint success on a fresh case is

$$
\frac34-\frac{2^{-n}}{16}.
$$

**The threshold is three readings in total per paired training case.** With two, even adaptive acquisition is uninformative. A pair of ordinary tests has a common law, a single test 4 is unchanged in distribution conditional on any ordinary test, and observing both final tests gives the same 2-by-2 counts in either world. Each adaptive path of length two is governed by one of these fixed laws. The [direct enumeration](../tools/pairaudit/evidence/theorem.json) checks all 56 subsets of size at most two.

To attain the full-word value with three readings, choose test 2 or test 3 by a fair coin once for the entire training phase. On each draw, buy that test on the second instrument and test 4 on both. Let $D$ be the exclusive-or of the two readings of test 4.

* With test 2, select P if all the test-2 readings equal their corresponding $D$. Otherwise select Q.
* With test 3, select Q if every test-3 reading differs from $D$. Otherwise select P.

In each world one coin choice is always correct. The other gives the wrong design with probability $2^{-n}$. Choosing a design for the wrong correspondence costs one of eight common successes. The resulting randomized procedure attains the exact displayed value even against the worse world. Each deployment still has three purchases of its own. This is an optimal **choice of design** under uncertainty, with no reward for guessing a diagnosis.

The assumption about missing identifiers matters. Giving the learner the public apparatus with a globally indexed list of candidate names removes this uncertainty. The [proof](../paper/correspondence-proof.tex) treats this finite example separately from training in the simulator.

~~~sh
python -BS -m tools.check_correspondence
python -BS -m tools.check_correspondence --verilog
~~~

The [independent enumeration](../tools/check_correspondence.py) keeps every attainable set, checks the policy matrices and solves a two-world decision problem with up to eight training draws. It also re-executes the optical constructions. The second command adds circuit replay with Icarus. Compare with the [saved values and observations](../results/audit/correspondence.json).

## Testing the objective on new instruments

The [exploratory protocol](../experiments/correspondence/PROTOCOL.md) changes the training payoff and the evaluation endpoint. Each trial still reveals only one public menu and a local transcript to the policy. Each optimizer update covers every hidden case of three matched circuit families on both instruments. Compare own returns, products on matching cases, products after shuffling the correspondence, and products with the other instrument's average. All four vectors are evaluated on the sampled actions. The new cohorts exclude system and response-table fingerprints from [10,128 earlier systems](../results/correspondence/cohorts.json).

The [two centralized references](../results/correspondence/reference) use both labeled tables. Only the unrestricted joint optimum bounds every policy's joint success. The second reference bounds the intersection **subject to both arms being individually optimal**. This qualifies the wording in the frozen protocol.

For example, on `aperture-00017` at three purchases, both marginal maxima are ten, but the best intersection while attaining both is seven. Buying the fixed subset 1, 2, 4 in both arms certifies the same eight cases. Optimizing for joint success reaches nine.

Entries are counts over all 16 cases per system. A strict difference means that **no pair of individually optimal policies** reaches the joint optimum on that system.

| Fresh cohort | Budget per arm | Optimize joint | Optimize each, then ties | Strict systems |
|---|---:|---:|---:|---:|
| 320 aperture systems | 3 | 2,860 | 2,761 | 63 |
| 320 aperture systems | 4 | 4,827 | 4,812 | 12 |
| 128 signed systems | 3 | 1,168 | 1,134 | 24 |
| 128 signed systems | 4 | 1,959 | 1,957 | 2 |

The observed gaps measure the cost of imposing marginal optimality, given full centralized design information. A learned local rule can fall further short. The randomized cohorts do not have the two-world exchange constraint. The training experiment asks whether changing how credit is assigned helps on new systems.

### What the learned policies achieved

We completed 48 fits with 36,864 training episodes each. The percentages below average the two budgets equally and include all 12 optimization seeds of each learned condition. The marginal column scores each arm separately. Joint success requires a certificate on both instruments for the same hidden case.

| Credit or policy | Aperture marginal | Aperture joint | Signed joint |
|---|---:|---:|---:|
| Initial | 44.57% | 33.58% | 35.34% |
| Own return | 69.95% | 62.03% | 64.68% |
| Shuffled correspondence | 67.89% | 59.71% | 62.36% |
| Average over permutations | 70.53% | 62.82% | 65.47% |
| Aligned correspondence | 69.02% | 60.96% | 63.92% |
| Greedy entropy | 67.19% | 61.92% | 62.79% |
| Entropy rollout | 74.10% | 68.37% | 70.41% |
| Joint optimum | 75.73% | 75.07% | 76.34% |

Neither planned comparison on 320 aperture systems shows a clear benefit from aligning the training rewards. Aligned minus shuffled was **+1.25 points [−1.52, 5.33]**. Aligned minus own was **−1.07 [−2.44, 0.30]**. The intervals are two-sided 97.5% percentiles over 10,000 paired draws across seeds and complete systems. All fits use the same training library.

The positive estimate against shuffling was unstable. Six seeds favored each method. Seed 211 scored 44.39% with shuffling and 62.04% with alignment. Leaving out one seed at a time gave differences from −0.24 to +1.68 points. Across all seeds, the increase in the product of individual success rates contributed +1.26 points and the within-system covariance of the two success indicators contributed −0.01. The apparent gain gave little evidence of better overlap conditional on individual performance.

The permutation average led alignment on both cohorts. The differences were +1.86 points [0.56, 3.10] on the aperture sample and +1.55 [0.28, 2.85] on the signed plates, using exploratory pointwise 95% intervals. Both trail entropy rollout. These are specific comparisons on known finite candidate libraries. They do not contradict the value of a paired observation in the earlier anonymous example.

[Training](../results/correspondence/tables/training.csv) · [Policies](../results/correspondence/tables/policies.csv) · [Paired differences](../results/correspondence/tables/contrasts.csv) · [All seeds](../results/correspondence/tables/seedwise.csv) · [Sensitivity](../results/audit/credits.json) · [Independent code](../tools/pairaudit/README.md)

## Related questions

The distinction between marginal outcomes and paired outcomes is familiar in [joint counterfactual bounds](https://ftp.cs.ucla.edu/pub/stat_ser/R271-A.pdf) and [principal stratification](https://www.biostat.jhsph.edu/~cfrangak/papers/preffects.pdf). [Centralized training with decentralized execution](https://arxiv.org/abs/1705.08926) also predates this study. The finite comparison here imposes the additional agreement on all named fixed diagnoses and asks how that restricts the value of paired experimental data. These are simulated measurements. The result does not license causal inference from observational measurements of different physical cases.
