# Can the first measurement anticipate its follow-ups?

[Technical companion](../output/pdf/fixed-batches.pdf) · [Six-test plan](../experiments/binding/PROTOCOL.md) · [Seven-test plan](../experiments/pooling/PROTOCOL.md) · [Edit a tree](../demo/starts.html)

Suppose that two instruments agree on **which names every fixed batch identifies**. Can a controller trained only on smaller instruments learn to change its first purchase? In these studies it sees one full response table, spends at most three measurements and uses an exact reader. All complete response vectors are different. There is no hidden instrument calibration here.

## Give the learner the right input

Pick a candidate first and second measurement. The four possible pairs of answers partition the names into cells. In each cell count two things.

1. How many names are left?
2. How many combinations of a surviving name and a third measurement would identify that name?

This second count records **where** the successes of fixed triples occur. With two names left, some test separates them. With at least three names, a single further binary test can isolate at most one. It can do so exactly when the second count is positive. This gives an exact classical rule. A neural policy using these inputs must still learn how to combine them.

The first study trained on size-16 five-test instruments, weighted over 1,560 representatives. It evaluated on 150 representatives of 1,520,640 ordered six-test pairs. The two arms in each test pair agree on every fixed success set. **Joint** sees the counts within each two-reading cell. **Marginal** knows both one-reading margins and the overall count. **Total** knows only the total. All three have the true counts later in the experiment. Only their opening input changes. Every method has access to just one instrument when acting, except the explicitly shared benchmark, which uses both.

| Six-test policy | Publicly visible input at opening | Identified | Opening with optimal continuation |
| --- | --- | ---: | ---: |
| Initial network | Joint | 4.23% | 7.48% |
| Total | Total counts | 6.06% | 6.09% |
| Marginal | Both margins | 6.56% | 6.60% |
| Joint | Two-reading cells | 8.67% | 8.67% |
| Entropy rollout | Predictions | 10.00% | 10.00% |
| Shared opening | Both tables, common action | 9.13% | 9.13% |
| Exact | Predictions | 10.85% | 10.85% |

Joint gains 2.109 percentage points over Marginal [1.742, 2.477], yet trails Shared by 0.463 [0.118, 0.891]. These are paired 98.75% bootstrap intervals over 16 seeds. Optimal use of Marginal's information alone would lose just $1/1716$ in probability. The difference between trained models therefore cannot be interpreted as the amount of information removed. [Records](../results/binding/tables/contrasts.csv) · [Information calculation](../results/binding/tables/information.csv) · [Independent score construction](../tools/bindingreplay/README.md)

## Change how the learner weighs its next choice

![Training with the locations of fixed diagnoses and the effect of changing the aggregation of future tests](images/acquisition.png)

A second study kept the 540-parameter network and the five-test training distribution. It changed how the opening score aggregates each candidate follow-up's learned vector. **Mean** averages all vectors. **Eligible** averages only informative tests. **Next** weights those by the policy's own second-action probabilities for that branch. **Opposite** computes the weights using the other answer's logits. **Max** takes separate maxima by coordinate.

The new primary cohort has 192 pairs with seven tests, 34 names, identical fixed successes and conflicting openings. Half have different optimal values. All 5,040 priority orders per pair are integrated. The 24 optimization seeds, rather than this number of orders, determine the sampling uncertainty conditional on those instruments.

| Planned seven-test difference | Percentage points | Interval |
| --- | ---: | ---: |
| Next minus Shared | −0.391 | [−0.955, 0.204] |
| Next minus Mean | +0.562 | [−0.033, 1.158] |
| Next minus Eligible | +0.614 | [0.012, 1.216] |
| Next minus Opposite | +1.236 | [0.679, 1.847] |
| Max minus Shared | −0.220 | [−0.633, 0.179] |
| Max minus Mean | +0.733 | [0.238, 1.225] |

The intervals use individual coverage $1-0.05/6$. Next reaches 8.40% and Max 8.57%, against Shared's 8.79% and the exact 10.26%. Max's first choices alone permit 8.89% with perfect continuation. The actual later decisions lose the advantage. On 256 additional single devices, Max scores 28.82% and entropy rollout 35.00%. [All policies](../results/pooling/tables/policies.csv) · [Crossed intervals](../results/pooling/tables/crossed.csv)

A [template audit](../tools/sevenaudit/README.md) found a post hoc structural heuristic that permits 9.39% with optimal continuation. A high score on this generator could arise from exploiting the template. [Exact resampling](../tools/seedlaw/README.md) preserves all ten original directional decisions across both studies, but Next's advantage over Eligible survives only eight of 24 single-seed omissions. The primary analysis retains every seed.

## Replay

With training dependencies and a C++17 compiler installed, run from the full repository root.

~~~sh
python -m experiments.binding.evaluate results/binding --check
python -m experiments.binding.analyze results/binding --check
python -m experiments.binding.export results/binding --check
python -m experiments.pooling.population results/pooling/data --check
python -m experiments.pooling.evaluate results/pooling --check
python -m experiments.pooling.analyze results/pooling --check
~~~

To refit, use `python -m experiments.binding.train work/binding` and `python -m experiments.pooling.train work/pooling`, then use those paths in the evaluation and analysis commands, omitting `--check`. The seven-test evaluator reads the original held-out panels by default. The exporter verifies the first Joint seed against the package. Independent checks reconstruct the [binding fits](../tools/bindingfit/README.md), [six-test trajectories](../tools/bindingreplay/README.md), [pooling fits](../tools/poolingfit/README.md) and [seven-test trajectories](../tools/poolingreplay/README.md).
