# What did the fixed-setting learner get right?

[Design](PROTOCOL.md) · [Weights and decisions](../../results/extension/deployment.npz) · [Scores](../../results/extension/tables/summary.csv) · [Paired changes](../../results/extension/tables/gains.csv) · [Intervals](../../results/extension/tables/contrasts.csv) · [Independent check](../../tools/extensioncheck/README.md)

**The learner found a useful threshold. Its training measurements left one question unanswered.** How much weight should a specimen receive when it agrees with the readings under only one calibration? A fixed instrument never presents that case. We imposed one answer, preserved every possible training score in exact arithmetic and reran the same search without updating any weights by gradient descent.

### What changed on fresh instruments?

Each of 320 new aperture pairs offers seven measurements and three purchases. One sensor's response depends on a hidden setting. Each arrangement contributes all 32 possible worlds. Both arrangements use the same tie order. An identification counts only if every surviving world names the same specimen. All policies use the identical public checker.

| Policy | Identified | Purchases per trial | Heads with correct signs for every two-setting cell |
| --- | ---: | ---: | ---: |
| Untrained | 13.189% | 2.917 | 0/24 |
| Extended start | 18.566% | 2.917 | 0/24 |
| Plan, Fixed | 13.705% | 3.000 | 0/24 |
| Plan, Extended | 35.566% | 2.998 | 24/24 |
| Plan, Circuit | 35.603% | 2.998 | 24/24 |
| Sample, Fixed | 12.549% | 3.000 | 0/24 |
| Sample, Extended | 35.455% | 2.998 | 24/24 |
| Sample, Circuit | 35.389% | 2.999 | 24/24 |
| Hand score | 35.620% | 2.997 | 1/1 |
| Hand score ignoring repeats | 22.803% | 2.999 | 0/1 |

Plan integrates the learning objective over trajectories. Sample uses sampled policy gradients. Both use full lookahead at evaluation. Fixed learned from the same circuit setting twice. Circuit learned from two settings that can disagree. Extended uses the corresponding Fixed fit with the rule below. Extended start applies the rule before learning. The best shared opening with optimal continuation identifies 6,638 of 20,480 worlds (32.412%). The [exact optimum](../../results/extension/analysis.json) is 7,295 (35.620%).

| Extended minus | Method | Change in percentage points | Adjusted interval | Gains | Losses | Seeds up / down / tied |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | Plan | +21.8612 | [20.9540, 22.7654] | 119,007 | 11,555 | 24 / 0 / 0 |
| Circuit | Plan | −0.0362 | [−0.0863, 0.0012] | 2,660 | 2,838 | 0 / 24 / 0 |
| Extended start | Plan | +17.0005 | [11.5736, 22.0677] | 93,408 | 9,847 | 24 / 0 / 0 |
| Fixed | Sample | +22.9057 | [21.9015, 23.9066] | 123,807 | 11,221 | 24 / 0 / 0 |
| Circuit | Sample | +0.0659 | [−0.0138, 0.1609] | 3,997 | 3,673 | 21 / 2 / 1 |
| Extended start | Sample | +16.8886 | [11.4604, 21.9576] | 92,975 | 9,964 | 24 / 0 / 0 |

Each contrast pairs 491,520 seed–world trials. The [20,000 crossed bootstrap draws](../../results/extension/bootstrap.npz) resample complete instruments and optimization seeds independently, retaining all arms and all ties. Endpoints at 1/240 and 239/240 give two-sided 99.1667% percentile intervals with a Bonferroni adjustment for the six stated contrasts. The intervals condition on the generator, training pools, tie orders, measurement model and supplied rule.

Both intervals against Circuit lie inside the specified descriptive band of ±0.1953125 percentage points and contain zero. Neither method establishes superiority. Extended Plan trails Circuit on every seed. Yet after summing over seeds the two tie on 309 instruments, and all 24 Extended Plan fits choose the very same trees on these systems. Treating the 491,520 trials as independent would miss that concentration. The hand score reaches the public optimum here. No gradient training is necessary for that result.

## How can two rules agree throughout training?

For a cell with $s$ compatible worlds and $n$ names, write $r=s-n$. The score per world is

$$3\tanh(4z),\qquad z=a/s+2br/s+c.$$

On Fixed, $s=2n$ and $r=n$. Only $a$ and $\rho=b+c$ are visible. The [protocol](PROTOCOL.md) calls this sum $\eta$. Extended replaces $(a,b,c)$ by $(a,-\rho,2\rho)$. Its argument before the gain of four is

$$z'(s,n)=(a+2\rho n)/s=(2n/s)z(2n,n).$$

This transports the original sign on a cell of $n$ names to **any multiplicities**. It also preserves each Fixed score. To classify one name positively and two or more nonpositively the original Fixed rule needs $a+2\rho>0$ and $a+4\rho\le0$. They imply $\rho<0$. Every one of the 48 Fixed fits satisfies these inequalities. All 48 transformed heads pass the [arbitrary-setting sign criterion](../../tools/leafproof/README.md) using exact ratios of the deployed numbers. The largest measured per-world score change on Fixed was below $1.67\times10^{-15}$ for the 48 fits. See [the numerical checks](../../results/extension/tables/invariance.csv).

The transformation is unique **within this score family** if we require equality on all Fixed cells and correct classification at every multiplicity. Two Fixed sizes already determine $a,\rho$. The contribution of one name appearing $t$ times to $sz$ is $c+(2b+c)(t-1)$. Correct one- and two-name verdicts require this number to stay in $(-a,-a/2]$ at every positive integer $t$. Hence its slope vanishes. Solving $2b'+c'=0$ and $b'+c'=\rho$ gives Extended. Many other extensions are possible if only two settings ever occur. Correct signs alone do not guarantee that maximizing the smooth score will choose an optimal tree.

### An exploratory diagnosis

Under two settings let $r$ count names appearing twice and $v$ names appearing once. For $\rho<0$, a positive score means

$$r+\lambda v<\theta,\qquad \lambda=\frac{c}{2\rho}=\frac14-\frac{b-c}{4\rho},\qquad \theta=-\frac{a}{2\rho}.$$

All Fixed cells have $v=0$. The optimizer receives equal gradients for $b$ and $c$, so Adam with equal initial moments preserves their difference in exact arithmetic. The [second implementation](../../tools/structurefit/receipt.json) found maximum first or last logged gradient discrepancy below $1.37\times10^{-14}$ and maximum change in $b-c$ below $2.78\times10^{-13}$.

We examined these coordinates and the decisions after seeing the results. Across all Fixed fits, $\theta$ ranges from 1.001 to 1.181 and $\lambda$ from 0.220 to 0.286. Two or three names seen once each therefore always get a positive score. Every sign error among the 152 possible two-setting count pairs involves only names seen once. Fixed Plan produced 171,205 positive scores on inconclusive terminal records, Fixed Sample 166,569. The public checker awarded zero identification points on those records.

Extended sets $\lambda=1$. For Plan, choosing the uncertain sensor first fell from 9,796 to 48 of 15,360 openings. Sample went from 10,228 to zero. The sensor can still be useful later. Extended Plan bought it on 60,720 of 491,520 trial paths, and Extended Sample on 57,412. Both have zero terminal sign errors. Every Extended Plan fit wins 7,284 worlds, eleven short of optimal. The [diagnostic script](diagnose.py) reads the stored coefficients as exact rational numbers and counts decisions directly from the trajectories.

## Timing, exclusions and reproduction

We designed the change after seeing [the source comparison](../structure/README.md). We fixed the rule, populations and six contrasts before generating this test set or deploying the rule on the archived fits. This is a local follow-up. The supplied invariance is a contribution by the analyst. Fixed data alone cannot identify it.

We screened 1,244 consecutive optical banks beginning at seed 147000000. Of these, 924 failed the qualifying-pair screen and none was rejected for collision. The [ledger](../../results/extension/data/ledger.jsonl.gz) and [receipt](../../results/extension/data/receipt.json) preserve the candidate stream and 55 earlier catalog fingerprints. Exclusions also included the four training pools. Acceptance requires conflicting optimal openings. This selected population does not represent arbitrary optical instruments.

With the [training dependencies](../../docs/reproduce.md) installed, run from the repository root.

~~~sh
python -m experiments.extension.data results/extension --check
python -m experiments.extension.evaluate results/extension --check
python -m experiments.extension.analyze results/extension --check
python -m experiments.extension.diagnose
~~~

To regenerate into a new directory, replace `results/extension` with the same unused path in the first three commands and omit `--check`. The last command reads the released records. The [evaluation](evaluate.py) checks the original 192-fit inventory. The two archives retain every decision and every resampling index. In `deployment.npz`, decode `record` into three low-to-high octal digits. Zero indicates no purchase. Subtract one from each positive digit for the test index. The associated reading is the specimen bit of `columns` for the actual setting. For example, world 18 uses bit 2 of setting 1. The [independent reconstruction](../../tools/extensioncheck/README.md) builds a second set of predictions, choices and uncertainty estimates.
