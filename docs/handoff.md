# Which measurements benefit from a learned policy?

Suppose a controller starts by splitting the possible rows as evenly as possible and ends by maximizing the mass it can certify with the final measurement. Is the learned rule useful in between?

On **512 fresh positive-aperture systems**, delegating those middle choices to a circuit-trained rule increased certification from **70.18% to 72.45%**. All twelve seeds improved. Replanning with a classical entropy policy still did better at 74.08%. The experiment tests the delegation of decisions. It cannot isolate a contribution from pretraining or the paired return estimator.

![Twelve matched seed differences per comparison. Learned interior choices beat entropy. Replacing the learned controller's opening and last test improves the budget average but has opposite effects at three and four purchases. With two optimized final tests the interval includes zero.](images/handoff.png)

## First locate the losses

The [retrospective analysis](../experiments/PREFIX.md) asks what an optimal continuation can recover after an agent has made $t$ actual decisions. Let $H_t$ count the diagnoses attainable after that switch. Each choice costs $H_{t-1}-H_t$ diagnoses, including a stop that leaves a recoverable case unresolved. Those nonnegative losses telescope to the whole gap from optimality. This is performance-difference accounting on the visited states. For a discounted formulation see [Kakade and Langford, Lemma 6.1](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf).

Subtract the losses of the paired selector from the losses of each comparator. Positive entries below favor the paired selector. The original 320 optical systems, both arms, both budgets and all matched training seeds are retained. Units are percentage points of all possible diagnoses.

| Compared with | First | Interior | Last | Total |
|---|---:|---:|---:|---:|
| Initialization | +8.85 | +13.71 | +4.14 | +26.70 |
| Conventional RL | +0.32 | +0.34 | +0.10 | +0.76 |
| Ordinary-menu RL | −0.52 | +0.02 | −0.18 | −0.68 |
| Greedy entropy | −0.92 | +2.56 | +2.57 | +4.22 |
| Entropy rollout | −2.07 | −0.07 | −0.72 | −2.85 |

The first line corresponds to 21,751 + 33,686 + 10,181 net successes out of 245,760. The gain over entropy reverses from +10.74 at three purchases to −2.31 at four. Each method visits different histories. The table cannot predict the effect of changing the policy midway.

[Switch counts](../results/prefix/data) · [All 660 contrasts](../results/prefix/contrasts.csv) · [5,214 per-replicate means](../results/prefix/seedwise.csv) · [Independent projection calculation](../tools/prefixcheck/README.md)

## Then change the controller

The [follow-up protocol](../experiments/handoff/PROTOCOL.md) was fixed locally before generating the 1,024 new systems, informed by earlier results. It reuses the original twelve final policies from each numerical training condition. No checkpoint or test cohort was selected by performance. The 512 apertures are the primary comparison here. Phase plates and adder circuits have 256 systems each. Both refinements and all 16 possible hidden rows receive equal weight. The reference reader reconstructs the evidence exactly.

A three-letter code gives the opening rule, the interior rule and the last rule. **E** maximizes the smaller branch size. **L** is the paired selector. **X** optimizes the certified mass in one remaining test. **D** substitutes an optimal last *two* tests, including X at the end. A single remaining class contributes its whole size. With two classes a test can separate them. With more classes only one can be isolated by a single binary measurement, so use the largest isolatable class. X and D break equal counts by balance and then index. The full exact planner instead minimizes total purchases on count ties. The fixed controller takes the lexicographically first optimal subset, skipping constant tests.

| Code | Budget 3 | Budget 4 | Portable CLI |
|---|---|---|---|
| EEX | E E X | E E E X | `entropy-last` |
| ELX | E L X | E L L X | `hybrid` |
| LLL | L L L | L L L L | `learned` |
| EED | E D X | E E D X | `entropy-two` |
| ELD | E D X | E L D X | `hybrid-two` |


## Planned comparisons on the 512 apertures

The first two estimates average budgets equally. The third is only for budget four because the strategies are identical at three. The intervals use 20,000 crossed resamples of whole training seeds and whole systems with identical resamples across contrasts. Each interval has nominal coverage $1-0.05/3$. Inference is conditional on the training sample and model family.

| Difference | Points | 98.33% interval | Positive seeds |
|---|---:|---:|---:|
| ELX − EEX | +2.27 | [1.77, 2.77] | 12/12 |
| ELX − LLL | +1.38 | [0.72, 2.09] | 12/12 |
| ELD − EED at four | +0.30 | [−0.50, 0.94] | 9/12 |

ELX identifies 37.10% of rows and certifies ambiguity on 35.35%. Against EEX these rates change by +4.05 and −1.78 points. It spends 3.301 measurements per row compared with 3.256. Against LLL, ELX identifies fewer singletons and certifies more ambiguous classes. ELX minus LLL is −0.43 at three and +3.20 at four. This comparison changes two parts of a decision tree. The replacement can affect which histories are encountered.

With two purchases optimized at the end, replacing the one intervening decision after the initial entropy split gave an inconclusive result. Likewise, the descriptive scores for a conventional or ordinary-menu middle were 72.28% and 72.59%, both close to 72.45% for the paired version. The initialization reached 58.48%.

| Descriptive mean over both budgets | Apertures | Phase plates | Adders |
|---|---:|---:|---:|
| EEX | 70.18% | 69.53% | 59.06% |
| ELX | 72.45% | 72.18% | 63.62% |
| LLL | 71.07% | 70.82% | 63.71% |
| EED | 73.27% | 73.08% | 63.58% |
| ELD | 73.42% | 73.20% | 64.19% |
| Entropy rollout | 74.08% | 74.06% | 64.58% |
| Exact adaptive | 76.61% | 76.32% | 67.51% |


## Replay the experiment

Run `python -m experiments.handoff.analyze results/handoff --check` with NumPy 2 to recompute all published statistics. The [complete commands](reproduce.md) include generation, CPU deployment and independent checks. The [small API example](api.md) runs the hybrid with the shipped policy and no training dependencies.

There are 11,534,336 policy–instrument–row trajectories. Each [path archive](../results/handoff/paths) includes the IDs, columns, test sequences with −1 for stops, final survivor masks, exact terminal classes, reference scores and the rule chosen for each depth. The [score archives](../results/handoff/scores) contain 348,855 distinct feature vectors when summed over panel banks and 16,745,040 logits. Ties follow the same index order within each instrument. Simulations and extra computation are free under the fixed measurement caps. This is a measurement comparison, with no claim of uniform inference time.

[Final tables](../results/handoff/tables) · [Planned and descriptive comparisons](../results/handoff/tables/contrasts.csv) · [Every seed mean](../results/handoff/tables/seedwise.csv) · [Independent implementation](../tools/handoffcheck/README.md)
