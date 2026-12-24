# Learn on matched instruments and transfer to different population sizes

Two instruments differ by one detector. The instruments agree on the full histogram of labeled answers for every pair of measurements. For every fixed subset of measurements, the positive cell sizes also agree after sorting. Nevertheless, **no first measurement is optimal on both instruments** at a budget of three. A policy that always picks the same first test for both must give up some expected success, even if it plans perfectly thereafter.

The [primary study](claims.md) used sampled circuits and held-out diffraction systems. It matched less information. Its first-action conflict occurred on three of 640 primary instrument–budget comparisons. The [five-test census](census.md) selects for that conflict. It lets us train on the stronger matching condition and test how the policy handles more or fewer candidates.

## Run a pair

From a checkout or the installed package, try

~~~sh
python -m probefork profiles --seed 17 --n 16 --domain optics > instruments.json
python -m probefork solve instruments.json --budget 3
python -m probefork solve instruments.json --budget 3 --arm right
~~~

~~~python
from probefork import Oracle, profile_pair

family = profile_pair(17, n=16, domain="optics")
a, b = (p.compile() for p in (family.left, family.right))
q = [[v.solved for v in Oracle(t).q(3)] for t in (a, b)]
print("New detector", family.slot)
print("Certified cases by first purchase", *q)
assert max(x + y for x, y in zip(*q)) < sum(map(max, q))
~~~

Choose 12, 14, 16, 18 or 20 candidates. In Python, `n=None` samples across sizes with census weights. The API samples a representative by its multiplicity and then randomizes row order, arm order, test order and polarity. It also supplies an old menu and a control detector which leaves the old indistinguishability classes intact. The training code uses direct table samples with a common column permutation and randomized arm order.

Both the circuit and aperture realization implement the same response table for a fixed seed. Reproducing the results with the other renderer checks the forward model. It cannot establish transfer between scientific domains. Every full word in an upgraded arm is distinct. This population tests identification under a budget. Use the base arm or the main generator to include irreducible ambiguity.

## What is held fixed?

The [local protocol](../experiments/strict/PROTOCOL.md) fixed five conditions and three primary comparisons for this follow-up. We already knew the census and earlier policies' behavior. Each run fits a fresh numerical SmolLM2 selector on 16-case systems for 384 updates with 96 episodes each. There are twelve optimization seeds. The score for a fixed policy integrates over every pair with its census multiplicity, both arms, all hidden rows and all 120 priorities for breaking exact ties. No empirical test-set resampling is needed.

| Candidates | Representatives | Ordered pairs | Best shared first choice | Unrestricted |
|---:|---:|---:|---:|---:|
| 16, training | 1,560 | 161,280 | 25.03% | 28.91% |
| 12 | 52 | 5,760 | 45.83% | 50.00% |
| 14 | 300 | 25,344 | 31.82% | 35.61% |
| 18 | 950 | 105,216 | 18.73% | 21.51% |
| 20 | 476 | 58,752 | 12.40% | 14.90% |
| All held-out sizes | 1,778 | 195,072 | 19.33% | 22.19% |

Both columns on the right allow exact continuation on each instrument. The shared choice is allowed to depend on the pair. It must be identical in its two arms. A random first purchase with optimal continuation gives 17.57% on the held-out sizes. Cases with 18 or 20 candidates account for 84.06% of that population. Subproblems and feature vectors can recur across sizes.

* **Together** uses both arms of each draw in one optimizer update with conventional own-return credit.
* **Apart** moves each second-arm draw forward by half the run, wrapping around. The hidden row, instrument, permutation and all random numbers for sampling actions move together. The draws are identical as multisets. The timing and optimizer state are different, so realized actions and purchases can differ.
* **Paired** uses the Together schedule and subtracts half the other arm's centered reward from each centered reward. The two actions are sampled independently conditional on shared inputs and the current policy.
* **Restricted** also uses this subtraction and withholds twelve higher-order coordinates. Its direct first-action inputs agree across arms.
* **Replaced** uses Together's update rule with different final columns, fixed across all seeds. It keeps the four common columns, the marginal number of positive readings and every old two-case split. Both new columns still separate every old tie.

Replacement is an imperfect control. Under the original weights, 1,536 of 161,280 draws retain the labeled pair matches, 480 retain all profiles and 22,096 retain incompatible openings. Only four representatives, of total weight 416, retain all three. Each reproduces the original two columns up to arm order. This intervention changes more than the degree of matching.

## Rebuild the sampling data

The installed [compressed projection](../probefork/data/strict.tsv.gz) stores only the row count, multiplicity and two support bit masks per record. The [census table](../results/census/population.tsv) also includes forced-opening values. The first command below can write a missing projection or check an existing one. It compares the uncompressed contents because gzip headers can vary by platform.

~~~sh
python -BS -m tools.profile_panels --export work/strict.tsv.gz
python -BS -m tools.profile_panels --export probefork/data/strict.tsv.gz
python -BS -m tools.profile_panels --verilog
~~~

The [physical check](../results/audit/profile-panels.json) tested 106,816 indexed profiles, 128 optical building blocks and 9,742 distinct circuit stimuli grouped by candidate count. No representative preserved every fixed batch's **named** diagnoses. For the stronger named guarantee see the [analytic examples](diagnosis.md).

## What transferred across sizes?

The [full deployment](../results/strict/tables/policies.csv) integrates over the 195,072 held-out ordered pairs. The rates below average 12 seed means for each learned condition. First uses the chosen initial test with an ideal continuation. Plan uses the rule to simulate continuations, choosing again at every step.

| Rule | Direct certification | First | Plan |
|---|---:|---:|---:|
| Entropy | 4.03% | 17.30% | 12.88% |
| Entropy with an exact final choice | 14.50% | 17.30% | 18.70% |
| Initial | 9.34% | 17.45% | 16.34% |
| Together | 15.70% | 17.58% | 19.95% |
| Apart | 16.11% | 17.41% | 20.34% |
| Paired | 16.54% | 17.69% | 20.58% |
| Restricted | 14.67% | 17.51% | 19.21% |
| Replaced | 16.05% | 17.38% | 20.59% |

| Planned direct contrast | Mean difference in points | 98.33% interval | Positive seeds |
|---|---:|---:|---:|
| Together minus Replaced | −0.35 | [−1.38, 0.69] | 6/12 |
| Together minus Apart | −0.41 | [−1.13, 0.33] | 4/12 |
| Paired minus Together | +0.84 | [0.10, 1.76] | 10/12 |

The [planned differences](../results/strict/tables/contrasts.csv) use 20,000 paired percentile resamples at level $1-0.05/3$ per comparison. See also the [replacement counts](../results/strict/tables/population.json).

The positive comparison concerns a credit rule conditional on the dataset. The other two contrasts leave the direction uncertain. After replanning, Paired and Replaced differed by less than 0.01 percentage points. The [64-seed follow-up](../experiments/confirmation/PROTOCOL.md) examines whether the direct gain recurs and whether it depends on correct partner assignment.

[Per-seed results](../results/strict/tables/per_seed.csv) · [Optimization records](../results/strict/weights) · [Random inputs](../results/strict/draws) · [Deployment archive](../results/strict/deploy) · [Independent replay of all 60 fits and 59,282,880 policy, arm and priority combinations](../tools/strictcheck/README.md)

The [six-test evaluation](named-transfer.md) asks how the same selectors respond when the number of available tests changes and every batch must identify the same named rows.


## The 64-seed follow-up

**The original advantage did not replicate.** We had seen all of the results above when we wrote the [follow-up protocol](../experiments/confirmation/PROTOCOL.md). It fixed two comparisons, a common analysis and the full list of new seeds, 17001 through 17064. The two populations and hyperparameters stay the same. This tests sensitivity to optimization randomness.

Together and Paired have the same meaning as above. Rotated subtracts half of another episode's centered return. It pairs the first arm of draw $i$ with the second arm of draw $(i+D)\bmod 48$, reciprocally. The shift $D$ is uniform from one through 47 and independent of the sampled actions. It changes every update. A repeated system can occur in different draws.

| Rule | Direct certification | First with ideal continuation | Replanned | Actual training purchases |
|---|---:|---:|---:|---:|
| Together | 16.27% | 17.43% | 20.51% | 7,065,753 |
| Paired | 16.12% | 17.51% | 20.37% | 7,065,577 |
| Rotated | 15.85% | 17.37% | 20.20% | 7,066,293 |

Each row covers 64 final policies. Every condition used 24,576 optimizer updates, 2,359,296 episodes and 7,077,888 padded actions. The [ledger](../results/confirmation/tables/training.csv) includes execution times. A [preflight replay](../results/confirmation/preflight/history.json) compared two earlier runs at seed 1009 before training. Their learning curves, traces and tensors agreed. Timing and serialized weight-file hashes can differ.

| Planned difference on direct certification | Mean in points | 97.5% interval | Median | Positive / tied / negative seeds |
|---|---:|---:|---:|---:|
| Paired minus Together | −0.15 | [−0.44, +0.16] | −0.25 | 26 / 0 / 38 |
| Paired minus Rotated | +0.27 | [−0.11, +0.68] | +0.18 | 34 / 0 / 30 |

![All seed effects and percentile intervals. In twelve earlier seeds Paired beat Together on ten. On 64 fresh seeds it won 26 times against Together and 34 against Rotated.](images/confirmation.png)

Both new intervals use 50,000 common paired bootstrap resamples of whole optimization seeds. The 195,072 held-out ordered pairs already cover the finite population. We weighted each pair equally and integrated over instrument, row and test priority within each pair. The 16-row training size has no weight in the two endpoints. Neither contrast satisfied its [decision rule](../results/confirmation/tables/decision.json). These results do not establish equivalence.

As a descriptive check, omitting one seed at a time gave mean differences from −0.195 to −0.117 points against Together and +0.167 to +0.305 against Rotated. The [arithmetic check](../tools/studychecks/confirmation.py) reconstructs the exact held-out rates from rational counts, then verifies every paired difference and its direction. It reads no weights.

[All contrasts](../results/confirmation/tables/contrasts.csv) · [Exact check](../results/audit/confirmation-exact.json) · [Per-seed scores](../results/confirmation/tables/per_seed.csv) · [Fit records](../results/confirmation/weights) · [Random draws](../results/confirmation/draws) · [Deployments](../results/confirmation/deploy)


The separate [optimizer replay](../tools/confirmcheck/README.md) reproduced all 192 fresh fits, including 73,728 updates, 7,077,888 training episodes and 21,197,623 actual purchases. For each checkpoint it reconstructed the action scores and tested the direct and replanned choices at all five population sizes. The [receipt](../tools/confirmcheck/receipt.json) covers a same-project implementation. Only the new seeds supply new evidence about optimization variability.
