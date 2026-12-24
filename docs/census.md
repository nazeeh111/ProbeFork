# What the policy can see

A selector might miss the right first experiment because its inputs hide a distinction, because its architecture cannot express the right preference, or because training never found the rule. We can measure these limits separately in a small, exhaustive study.

## A pair no direct selector in the study can solve optimally

In the [offline lab](../demo/README.md) open **Hidden tie**. For a command-line version, use

```sh
python -m probefork construct feature-tie > tie.json
python -m probefork solve tie.json --budget 3 --arm left
python -m probefork solve tie.json --budget 3 --arm right
python -m probefork play tie.json --policy learned --arm right --row 0
```

The same twelve masks have the following optimal identification counts after committing to each opening. These are counts out of twelve, with two more purchases.

| First detector | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Reference +2i | 5 | **6** | 5 | 4 | 5 |
| Reference −2i | 5 | 5 | **6** | 4 | 5 |

Only detector 4 changes. Every one of the 34 numerical features of every action is **identical between panels**. The supplied feature matrix alone therefore forces the same first-action distribution. Even revealing the full predictions after this first test allows at most 11 of 24 across equally weighted arms. Choosing separate starts allows 12. This is the smallest possible row count for disjoint optimal openings among [these five-test pairs](../tools/extrema/README.md).

[The proof](../paper/census-proof.tex) extends this observation to arbitrary matching order. The [integer audit](../tools/check_feature_tie.py) checks all branch summaries including distance histograms through five remaining shares, both parity offsets, and executable physical examples. At higher orders, common auxiliary purchases can be optimal. The loss of 1/24 concerns committing to the first original query or completing its parity encoding. This differs from forcing the [literal first action](../tools/openings/README.md).

## A finite population with known decision limits

Take five binary tests, three purchases, distinct complete words and a uniform prior. Change just the fifth test and require both versions to resolve all old ties. Match every labeled pair and every indexed batch profile. Keep only systems on which the two optimal opening sets are disjoint.

Of 19,590,876 qualifying ordered support pairs before this last filter, 356,352 survive. The [population table](../results/census/population.tsv) holds 3,338 weighted records. Its weights account for both arm orders and the symmetries eliminated by enumeration. Different records can still be isomorphic. Draw the ordered pair uniformly, give both arms equal mass, and average across every truth within each arm. Apply the same random order of the five columns on both arms and at all later decisions. All 120 priority orders enter.

| Information available for the first choice | Best mean certification with ideal continuation |
|---|---:|
| Uniform action without using any observations | 20.398% |
| Separate score of each restricted vector | 21.732% |
| Joint rule on all restricted vectors | 21.820% |
| Best single common opening chosen separately for each pair | 21.908% |
| Separate score of each full vector | 25.084% |
| Joint rule on all full vectors | 25.115% |
| Full public table | 25.235% |

For the joint rule, group menus by their unordered multiset of features. Conditional on that input, copies of a feature are exchangeable. For each type, average its forced value over its copies and accumulate the population-weighted contributions of all menus with that input. Choose the highest total. This is an attainable lookup bound for this population. Full features yield 245 distinct multisets, restricted features 153. The two full arrays agree **in column order** on 9,984 ordered pairs.

A scalar scorer must induce a single weak order of feature types across all menus. The checker optimizes this order including ties. For fourteen-row supports encoded by integers 108162472 and 108193162, features for test 0 agree across the two supports and features for test 4 do too. The two menus require opposite strict preferences. The unavoidable loss from a pointwise scorer compared with the full joint lookup is exactly 1/3248. These pointwise bounds were derived after the [study design](../experiments/CENSUS.md).

## What the models did

| Method | First choice with ideal continuation | Full direct policy | Replanning throughout |
|---|---:|---:|---:|
| Row entropy | 19.89% | 3.87% | 16.00% |
| Entropy with exact final purchase | 19.89% | 16.62% | 21.30% |
| Initial numerical selector | 20.33% | 13.57% | 19.65% |
| Conventional RL | 20.16% | 17.63% | 22.59% |
| Paired RL | 19.94% | 17.80% | 22.71% |
| Paired RL with restricted inputs | 20.08% | 17.40% | 22.26% |
| Trainable grid | 20.00% | 18.06% | 23.09% |

The trained selector's first action trailed even a random opening here. Its correct late decisions made it a useful model of future choices. Paired rollout beat the common first-action ceiling in 9 out of 12 seed averages. Conventional rollout did so in 10 and the trainable grid in 11. The denominator is fixed for the finite population. There is no random sample of apparatuses on which to base a sampling interval. See the [exact scores by seed](../results/census/per_seed.csv), [full method comparison](../results/census/policies.csv) and [rational bounds](../results/census/information.csv).

### A certificate about the trained weights

After two distinct purchases, every survivor has the same two measured bits. On a five-test menu with distinct words the survivors now form a subset of the three-bit cube. A final split earns exactly the number of singleton sides. Only 48 four-word subsets and 24 five-word subsets admit unequal scores across legal actions. All relevant input vectors for original sizes 12, 14, 16, 18 and 20 occur in the archived logits.

For all 60 trained numerical or grid checkpoints in this analysis, the best optimal action scores strictly above every inferior action. The minimum logit gap is 1312145/1048576 across all decisive comparisons. Only initializations 127, 191 and 223 also pass. Thus with two purchases left, simulating one more decision with a trained base gives the exact continuation value of every candidate. Replanning is optimal **after** its own first action. This covers all 1,995,537,270 distinct supports of these sizes by combinatorial counting, including supports outside the matched study. The certificate checks only 50 distinct feature vectors. It uses a single recorded float32 logit per vector and does not certify unrestricted batch arithmetic or other architectures.

## Reproduce

Run from the source root. These commands check the population and the individual feature collision using only the standard library.

```sh
python -B -S -m tools.check_census --population-only
python -B -S -m tools.check_feature_tie
```

With the [research dependencies](reproduce.md), the independent checker verifies the evidence without calling the original planning or feature code. `--weights` also reconstructs the scores with the recorded CPU convention. Omit it to work directly with the archived logits.

```sh
python -m tools.check_census --suffix --weights
python -m tools.check_census --weights
python -m tools.census
python -m experiments.census build
python -m experiments.census evaluate --folder work/census-run
```

The [full audit](../results/audit/census/release.json) covers 764,768 graph states and 59,282,880 combinations of weighted record, arm, policy and priority, each including a direct and rollout decision. Its [terminal certificate](../results/audit/census/suffix-certified.json) was a retrospective check. This family was chosen for its diagnostic difficulty. It includes examples studied during development. Its results do not estimate the prevalence of these failures in the random generators.
