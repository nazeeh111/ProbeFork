# When all fixed experiments identify the same cases

A selector can give different answers to two identical-looking instruments because its inputs change, because the tests are ordered differently, or because it can simulate future readings. This challenge separates those explanations. Change **one of six tests**. For every fixed batch of any size, the two versions identify exactly the same named cases, and the distributions of posterior set size agree. All frequencies of pairs of readings match. With three purchases, there is **no optimal starting test in common**. Neither instrument can outperform the other under optimal planning.

## Try the challenge

~~~sh
python -m probefork named --seed 17 --n 30 --domain optics > instruments.json
python -m probefork solve instruments.json --budget 3
python -m probefork solve instruments.json --budget 3 --arm right
~~~

~~~python
from probefork import Oracle, named_pair

pair = named_pair(17, n=30, domain="optics")
a, b = (p.compile() for p in (pair.left, pair.right))
left, right = ([v.solved for v in Oracle(t).q(3)] for t in (a, b))
print(left, right)
assert max(left) == max(right)
assert max(x+y for x,y in zip(left, right)) == 2*max(left)-1
~~~

Pick 26, 28, 30, 32 or 34 candidates. Use `n=None` in Python to draw across the whole population with census weights. The [sampler](../probefork/profiles.py) chooses a representative, then randomizes its presentation. The control detector preserves the base resolution, while both upgrades make every complete row distinct. In the two upgraded arms a positive score always requires a unique identification. Use the base to practice proving irreducible ambiguity.

For a system where **both** the optimal value and the required start change, [edit the seven-test example](../demo/starts.html). The [threshold and construction](diagnosis.md) distinguish that example from the six-test population.

## What was counted

There are 1,608 normalized records with disjoint optimal first choices in the [exhaustive search](../tools/sixcheck/README.md). Different records can describe the same pair up to symmetry. The [orbit check](../tools/namedpopulation/README.md) reduces them to 150 distinct representatives. Each represents 7,680 or 15,360 ordered pairs of response supports with the changed test in the same position. Each ordered pair contributes once, regardless of how many assignments of case names satisfy the conditions.

Case reordering does not change a uniform average or the 34-dimensional features. Reversing a test exchanges branches before the encoder sorts them. It preserves row distances and all candidate splits. Permuting tests permutes their scores. We average over all 720 priority orders, one shared order per pair throughout a run. We average both arms. Those symmetries justify orbit weighting for these policies. A rule that can read case numbers, test labels or signed rather than sorted responses would need its own analysis.

| Cases | Representatives | Ordered pairs | Fixed | Common start | Optimum | Paired | Paired with rollout | Classical with rollout |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 | 15 | 168,960 | 7.69% | 13.46% | 15.38% | 9.86% | 13.22% | 14.17% |
| 28 | 59 | 583,680 | 6.91% | 9.12% | 10.90% | 5.57% | 8.61% | 10.13% |
| 30 | 55 | 568,320 | 6.31% | 8.33% | 10.00% | 4.54% | 7.65% | 9.16% |
| 32 | 18 | 176,640 | 5.71% | 7.81% | 9.38% | 4.23% | 7.38% | 8.73% |
| 34 | 3 | 23,040 | 4.90% | 7.35% | 8.82% | 4.17% | 6.94% | 7.03% |
| **Weighted** | **150** | **1,520,640** | **6.60%** | **9.13%** | **10.85%** | **5.49%** | **8.60%** | **10.00%** |

Paired here uses the [original circuit-trained selector](smol.md). The classical base maximizes binary response entropy except with one measurement left, when it maximizes the number of singleton children and breaks ties by balance. Rollout simulates the base to the end from both answers to each proposed purchase. It makes one purchase and recalculates. Common start chooses the best **single opening for each pair**, then optimizes each continuation separately. The extra simulations cost no measurement units.

## A test of extrapolation

The [frozen local protocol](../experiments/namedsix/PROTOCOL.md) preceded scoring here. It followed inspection of the census and the primary transfer findings. The populations were selected for conflicts. No new model was trained for this evaluation. The primary circuit selectors trained with seven tests. The [size-transfer policies](strict.md) trained with five. Both face six here. The candidate count exceeds the native training range. All score comparisons are descriptive, with 20,000 paired bootstrap draws over the twelve optimization seeds within each study. Symmetry copies are not independent replicates.

- The paired circuit policy beat its own initialization by **1.93 points** [0.84, 2.85] and the conventional policy by **0.22 points** [−0.49, 1.10]. With optimal continuation its chosen opening reached 7.69%. A random opening with optimal continuation reached 7.62%.
- Replanning gained **3.11 points** [2.76, 3.47] over the direct paired policy. It still fell short of the common-start reference by **0.53 points** [−0.96, −0.07] for rollout minus reference. The paired rule chose an optimal first test in both arms on 0.46% of pairs and priorities directly and 22.26% with replanning. The classical rollout reached 61.65%.
- The Paired and Together rules trained on five tests each reached 5.64% directly. Their difference on six tests was +0.001 points [−0.67, 0.62]. The score difference detected on the original size split did not recur clearly here.
- **Plain greedy entropy had zero successes**, even allowing arbitrary tie choices at every history. Across all 300 representative arms, the smallest reachable sets after successive greedy choices had 13, 6 and 2 members. An [independent traversal](../tools/twoleft/README.md) checks every tie branch. An exact final purchase raises the direct result to 4.64%.
- Both paired circuit rollout and classical rollout spend three measurements on average. The exact reference can stop on hopeless branches and uses 2.66. The directly deployed paired circuit policy averages 2.99996. Measurement count excludes table simulation and CPU time.

## What can the policy see?

For a directly chosen opening, allow optimal continuation. The second column below gives the best choice from the whole unordered collection of test features. The third allows an arbitrary scalar rule applied separately to each test, then breaks ties by priority. These bounds are retrospective. A ranking that uses the evaluation set does not measure generalization.

| Observations at the opening | Whole menu | Scalar per test |
|---|---:|---:|
| All 34 coordinates | 9.606% | 9.353% |
| Twelve higher-order coordinates withheld | 9.128% | 9.128% |
| Full table and permission to simulate | 10.854% | — |

The full feature vectors coincide at every corresponding index on 1,105,920 ordered pairs. If the index order is dropped, the multisets agree on 1,152,000. These are distinct restrictions. A winning feature can move between indices while the multiset stays the same. Restricted inputs coincide position by position on all pairs.

An extra 14 representatives defeat every scalar ranking. For every test optimal on either arm, that test's features match between the arms. The order among those contenders stays fixed, so the rule must give up at least one certification across the pair. [Explicit score lists](../tools/transfercheck/pointwise/verified.json) and the [attainment argument](../tools/transfercheck/README.md) prove equality. The classical rollout can exceed the feature bound because it can query the simulator at hypothetical future states.

## Evidence

[Inputs](../results/namedsix/population.tsv) · [Weights and source digests](../results/namedsix/evaluation.json) · [Decision archives](../results/namedsix/six) · [Exact controls](../results/namedsix/tables/information.csv) · [All means](../results/namedsix/tables/policies.csv) · [Seed results](../results/namedsix/tables/per_seed.csv) · [Contrasts](../results/namedsix/tables/contrasts.csv)

The [independent deployment program](../tools/transfercheck/README.md) regenerated 1,781,568 logits and verified 49,285,440 combinations of policy, arm and priority, including the separate seven-test diagnostic. That example is [filed separately](../results/namedsix/seven) and excluded from six-test aggregates. The [physical replay](../results/audit/named-panels.json) includes every compact representative and a separate realization of the seven-test pair. All of these replays took place within this project.

## Which decision matters most to a balance heuristic?

Give an agent the exact planner and impose a single restriction. At a designated depth it must split as evenly as possible. All ties are settled in its favor. On these 300 representative arms the [constrained optimizer](../tools/twoleft/balance.md) reaches a weighted 8.33% when the restriction is on the first purchase, 9.00% on the second and 6.04% on the last. In the last case the restriction costs at least one diagnosis on **every** arm.

For distinct response words the [three-coordinate rule](../probefork/short.py) chooses count-optimal tests with up to two purchases left. Simulating it over both possible answers to the first test therefore achieves the full 10.85% at three purchases. This is a model-based calculation. It differs from the 10.00% row in the table, which uses a rollout of entropy with only its final step optimized. [Exactly ten coordinate triples](../tools/twoleft/classification.md) suffice when given both population sizes and width. With [repeated complete words](../tools/twoleft/duplicates.md), even the whole 34-coordinate representation can be insufficient.
