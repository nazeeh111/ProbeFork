# When identical readings call for different experiments

[Try the optical trial](../demo/evidence.html) · [Measurement protocol](../experiments/placement/DATA.md) · [Training protocol](../experiments/placement/PROTOCOL.md) · [Paper](../output/pdf/probefork.pdf)

An instrument has seven binary tests, two possible settings and sixteen candidate specimens. An independent uniform draw selects a setting and a specimen. Both stay fixed for up to three purchases. A controller sees **one arrangement** of the apparatus, including both possible prediction tables with specimen rows aligned. It never sees the sampled setting or the specimen.

## Try two setups of one detector

![Apertures, detector predictions, and forced opening counts for the first optical pair](images/evidence.png)

Both setups use the same 16 masks. The test at index 2 can be in configurations X or Y in A, X or Z in B. X, Y and Z correspond to distinct optical detector specifications. Suppose detector 1 read one and detector 4 read zero. Only masks 1 and 4 remain.

- In A, detector 2 reading zero proves mask 1. The setting remains uncertain.
- In B, the same zero leaves mask 1 with X and mask 4 with Z. No available detector can distinguish them. That is an ambiguity certificate for the world and insufficient evidence to name the mask.

Run from the repository root, using a fresh directory for the exported setups.

~~~sh
python -m probefork placement
python -m probefork placement --arrangement A > setup-a.json
python -m probefork placement --arrangement B > setup-b.json
python -m probefork unknown setup-b.json --plan learned --setting 0 --row 10
python -m probefork unknown setup-b.json --plan verified --setting 0 --row 10
~~~

The first command gives optimal counts under each forced opening, including the best continuation after the first reading. In A the best first tests are 1 and 4, giving ten public wins each. In B the best is 6, giving twelve. Choosing a single opening for both costs two of the 22 available identifications. The later commands replay a full policy. The chosen row and setting belong to the evaluator alone. The command uses increasing indices for final ties. The research runs use a shared random order per instrument.

~~~python
from probefork import generate_placement

pair = generate_placement(126000002, domain="optics", attempts=1)
for arm in (0, 1):
    trial = pair.episode(arm, setting=0, row=1)
    obs = trial.measure(1)
    for j in (4, 2):
        obs = trial.measure(j)
    report = obs.prove()
    print(obs.history, obs.specimens(), report.verdict, trial.submit(report).reward)
~~~

The two name sets are `(1,)` and `(1, 4)`. The exact proof builder always reports **all** compatible worlds. Whether a valid report proves the requested identity depends on the objective. See [the three reader rules](unknown.md#three-questions-a-valid-report-can-answer).

## What the two swaps control

In both setups the six ordinary tests leave two particular pairs of names inseparable, 1 with 4 and 9 with 14. Every possible changed measurement splits both pairs within each setting. Y agrees with X by name on the first pair and reverses the second. Z reverses the first and agrees on the second. Y and Z are identical elsewhere.

Exchanging the two names within each pair on the second setting matches every world in A to one in B with the same reading on every test. This proves that **any common policy based only on the purchased readings has the same history distribution**. The number of names left after any one measurement also agrees. The policies can still use the model's cross-setting correspondence. A successful experiment must choose when to exploit it.

For an opening $j$, let $Q_i(j)$ count public wins out of 32 on setup $i$, allowing every subsequent decision to be optimal on that setup. Under an equal choice of A and B the limit for any shared opening distribution is

$$
 B=\max_j\frac{Q_A(j)+Q_B(j)}{64}.
$$

Allowing distinct openings gives $V=(\max_j Q_A(j)+\max_j Q_B(j))/64$. All included pairs must have $V>B$. At most four public wins separate the two values on the 64-world scale for this particular two-swap intervention. [Proof and all 22 possible count profiles](../tools/readergap/SWAPS.md)

The benchmark generated 38,366 apparatus banks to find 1,344 accepted pairs. The training set contains 512 selected circuits. The five transfer cohorts contain 832 instruments. The acceptance criteria exclude data collisions and require incompatible optimal openings. **These data cannot estimate how common such conflicts are.** The [earlier study](unknown.md) used separate systems without the opening-conflict screen.

## What was learned

Plan scores a prospective terminal cell containing $s$ worlds and $n$ distinct names by
$$
 3s\ \tanh\big(4[a/s+2b(s-n)/s+c]\big).
$$
It learns three scalars from end-of-episode rewards. The planning algorithm and the prediction tables are supplied. Search adds both children's scores, maximizes over purchases inside each future branch, and replans after a real observation. Sample uses sampled policy gradients. Plan integrates over action and outcome probabilities. The 24 seeds, optimizer steps and batch size are the same. The number of simulated outcomes differs. Neither method receives labels for the best test.

![Public proof rates after a chosen opening and with actual continuation, then sensitivity to duplicate setting labels](images/placement.png)

The primary population has 320 aperture pairs. Each training seed is evaluated on both arrangements and all 32 possible worlds. Intervals resample seeds and whole pairs as crossed factors. These are the five planned comparisons in percentage points.

| First minus second | Difference | 99% interval |
| --- | ---: | ---: |
| Plan minus common opening | +3.1795 | [3.0922, 3.2751] |
| Sample minus common opening | +3.0570 | [2.9228, 3.1809] |
| Together minus Plan | −0.0022 | [−0.0165, 0.0053] |
| Together minus Apart | −0.0004 | [−0.0045, 0.0033] |
| Together RL minus Apart RL | −0.0517 | [−0.1630, 0.0175] |

Together presents both alternatives of an instrument within the same batch. Apart presents them in two successive updates. Both receive the same examples over the block. The suffix RL means sampled policy gradients. Plan uses earlier circuits without the conflict filter. Comparing Together to Plan changes the training pool as well. None of the last three intervals establishes a pairing benefit.

| Population | Untrained | Earlier local policy | Plan | Sample | Split and replan | Common opening | Optimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive apertures | 13.03 | 28.72 | 35.86 | 35.74 | 29.78 | 32.68 | 35.87 |
| Signed phase plates | 12.79 | 27.53 | 35.38 | 35.24 | 29.68 | 32.19 | 35.38 |
| Homometric masks | 13.21 | 28.19 | 35.71 | 35.61 | 29.49 | 32.56 | 35.77 |
| Rewired faults | 13.79 | 30.02 | 37.16 | 37.11 | 31.13 | 34.01 | 37.16 |
| Adder circuits | 11.70 | 28.50 | 35.21 | 35.13 | 30.04 | 32.23 | 35.21 |

All entries are percentages of supported public identifications. The hand score $(3,1,-2)$ matches every optimal count in these cohorts. An independent [circuit counterexample](../tools/placementreplay/WITNESS.md) shows that this agreement does not hold universally. Plan uses almost all three purchases on apertures. The exact public solver averages 2.806. These results support the use of supplied model search. They do not show an advantage over the analytic rule.

**Cost of the shared strategy.** The recorded comparator takes the first count-maximizing opening in the shared priority order, then minimizes purchases among successful continuations. In a [separate tie check](../results/refinement/shared-costs.csv), minimizing total purchases from the start changes 166 of 320 aperture openings. Both choices identify 6,693 of 20,480 cases. The total cost falls from 57,672 to 54,974 purchases, or 2.816 to 2.684 per case. The count bound does not imply a cost bound.

## Which parts transfer?

- **A shallow rule can pass.** During review, a [two-step upper-bound policy](../tools/shallowcheck/README.md) reached 6,894 / 20,480 with 54,486 purchases. It used the full predicted words and no training. The shared-opening test detects arrangement sensitivity. It cannot by itself identify how the policy achieved it.
- **Sign of the head.** The [four-cell test](../tools/leafproof/README.md) verifies all 24 Plan and all 24 Sample heads for two settings. This applies to the binary threshold used in `--plan verified`. It does not certify smooth magnitudes. A [constructed family](../tools/smoothgap/README.md) lets a perfect sign lose every public diagnosis under smooth search.
- **Repeated labels.** Repeating every calibration label twice leaves the experiment and even the ranking of individual outcomes unchanged. Yet Plan's rate falls to 26.50%. [Move the slider](../demo/copies.html) · [See the reversal and the correction](../experiments/refinement/README.md).
- **Lookahead.** At any order $k$ the [stronger challenge](../tools/depthcheck/README.md) hides differences in every surviving-name count through $k$ purchases. One additional step can make a shared opening lose a third of the attainable diagnoses. [The small-menu variant](../tools/depthcheck/COMPACT.md) gives the exact minimum width under minimum affected support.
- **More visits.** If the arrangement is also hidden, the raw readings on repeated visits cannot expose it. A public success bit can. [Optimal disclosure and when to seek it](../tools/placementcheck/FEEDBACK.md).
- **Recorded measurements.** All 24 Plan heads reach the exact public count on all 152 archived designs at three purchases. Differences appear at four. [Replay the airfoil and infrared records](../experiments/archival/README.md).

[Every policy](../results/placement/tables/summary.csv) · [Seed-level records](../results/placement/tables/per_seed.csv) · [Crossed intervals](../results/placement/tables/contrasts.csv) · [Physical checks](../tools/placementcheck/README.md) · [Fit reconstruction](../tools/placementfit/README.md) · [Deployment audit](../tools/placementreplay/README.md)
