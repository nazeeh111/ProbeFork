# Whose measurements should calibrate a certificate reader?

[Design](PROTOCOL.md) · [Class frequencies](FREQUENCIES.md) · [All results](../../results/temperature/tables/summary.csv) · [Intervals](../../results/temperature/tables/contrasts.csv) · [Secondary comparison](../../results/temperature/standardized.json)

A correct list of candidates does not guarantee that a reader knows when the list is final. In this study, a three-class reader recovered every surviving set on 245,760 fresh optical trials with the learned selector. It incorrectly said “unresolved” **66,096 times**. It made 47 unsupported positive claims. Changing how we fit a confidence scale can change how alarming the errors look, while leaving every one of those decisions in place.

## What changed

All instruments here have a **known** configuration. A positive verdict requires either one survivor or a complete class that agrees on every remaining measurement. All other records require a separating test. We kept the [twelve circuit-trained readers](../../results/readers) and the [twelve learned selectors](../../docs/smol.md) fixed. We changed which histories supplied labels for fitting temperature. The reader receives the set of measurements and outcomes, without the identity of the policy.

We used 128 fresh circuits and 128 fresh apertures for calibration. On each population we collected evidence under each of four policies. For every reader and collection policy, minimize average log loss on 8,192 labeled histories over 81 prespecified temperatures. The [96 choices](../../results/temperature/scales.json) were frozen before test evaluation. We held out 320 other positive apertures, 160 circuits, 128 signed phase plates and 128 homometric systems. No system appears twice under the study's fingerprint rules. These are simulated libraries under the same generators. Different libraries can share an apparatus.

The four policies differ in which tests they purchase. **S** uses the learned selector with its corresponding reader seed. **R** samples uniformly among informative tests. Entropy maximizes immediate information and rollout considers future entropy choices. Each policy had budgets of three and four, both upgrades and every hidden row. Twelve seeds share the systems and classical acquisition trees. The 3,047,424 reader evaluations including calibration come from 992 systems. We keep those dependencies in the analysis.

## Four planned comparisons

We report mean three-class Brier score, the sum of squared probability errors. Lower is better. With the learned selector deployed on positive apertures, raw confidence scores **0.4237**. Applying the previous random-subset and full-reading scale gives **0.4392**. The new fits use complete policy trajectories with identical budgets and sample counts. This changes the question from whether the historical scale worked to how much the source of these trajectories matters.

| Calibration data | Test with S | Test with R | Test with entropy | Test with rollout |
| --- | ---: | ---: | ---: | ---: |
| Circuits, S | 0.3704 | 0.2434 | 0.4504 | 0.4565 |
| Circuits, R | 0.4058 | 0.2609 | 0.4912 | 0.5011 |
| Circuits, entropy | 0.3601 | 0.2387 | 0.4383 | 0.4432 |
| Circuits, rollout | 0.3498 | 0.2343 | 0.4265 | 0.4298 |
| Apertures, S | 0.3165 | 0.2271 | 0.3875 | 0.3842 |
| Apertures, R | 0.3276 | 0.2270 | 0.4005 | 0.4001 |
| Apertures, entropy | 0.3135 | 0.2289 | 0.3833 | 0.3786 |
| Apertures, rollout | 0.3125 | 0.2296 | 0.3821 | 0.3768 |

Compare down a column. Across columns the actual target verdict can change with the evidence. A low Brier score does not imply that the policy bought useful measurements.

| Difference in Brier score | Estimate | 98.75% interval | Positive / negative seeds |
| --- | ---: | ---: | ---: |
| Raw minus circuit S, testing S | +0.0533 | [0.0249, 0.0818] | 11 / 0 |
| Circuit R minus circuit S, testing S | +0.0354 | [0.0219, 0.0491] | 12 / 0 |
| Aperture R minus circuit S, testing S | −0.0428 | [−0.0673, −0.0228] | 0 / 12 |
| Second difference minus the same difference testing R | +0.0179 | [0.0101, 0.0256] | 11 / 1 |

**The interaction does not imply a crossover.** Both S and R benefited from circuit S over circuit R. The benefit was larger for S. Access to labeled aperture examples outweighed the advantage of matching the policy in the third comparison. The extra entropy and rollout comparisons are descriptive.

The [20,000 crossed draws](../../results/temperature/bootstrap.npz) resample the twelve seeds, circuit calibration systems, aperture calibration systems and deployment systems. Each draw refits the relevant scales. All histories and arms belonging to a sampled system stay together. Two-sided percentile intervals use a Bonferroni adjustment for four comparisons. They are approximate and conditional on the original training pools, generators and policy realizations. The earlier exploratory analysis used different systems. Neither study was externally registered.

## How much comes from the mixture of claims?

On a given circuit, different tests can make different conclusions warranted. We specified a [secondary comparison](FREQUENCIES.md) before evaluating the frozen models on the new data. Within each reader, budget and arm, we gave random, S and entropy calibration the same mixture of the three true verdicts, averaging their original frequencies. We retained each policy’s class-conditional losses and refitted all three scales. All categories had support in every stratum, including the bootstrap refits. No optical test labels were used for this weighting.

On the original S deployment the circuit random-minus-entropy gap went from **+0.04564 to −0.00371**. The prespecified change was −0.04935 with a 95% interval of [−0.06022, −0.03550]. The weighted Brier scores were 0.3730 for S, 0.3755 for random and 0.3792 for entropy. This comparison shows sensitivity to the class mixture. The adjusted point estimates alone establish neither equivalence nor a unique cause. Inspect the [counts and draws](../../results/temperature/standardized.npz) and [scales by seed](../../results/temperature/tables/scales.csv).

## Confidence at a fixed cutoff

A scale of 1.5 and an additional scale of 2 were motivated by checks on older systems. Both were fixed before this evaluation. The latter improved the Brier point estimate beyond any circuit fit. A reason to measure both errors and coverage is that softening confidence moves many correct predictions below the cutoff too.

| Confidence treatment on S | Brier | Verdicts at least 95% confident | Errors among them |
| --- | ---: | ---: | ---: |
| Raw | 0.4237 | 175,683 | 20,359 |
| Historical | 0.4392 | 184,407 | 22,925 |
| Circuit S | 0.3704 | 114,529 | 2,148 |
| Fixed 1.5 | 0.3697 | 115,833 | 4,420 |
| Fixed 2 | 0.3373 | 49,760 | 893 |
| Aperture R | 0.3276 | 55,685 | 86 |
| Aperture S | 0.3165 | 42,119 | 57 |

Across all [15 treatments](../../results/temperature/tables/standardized.csv) every error at that cutoff was a refusal. The verdict accuracy stayed at 179,617 / 245,760 (73.09%). The test choices, rewards and valid reports also stayed fixed. Confidence alone cannot repair the missed diagnoses.

The signed plates and homometric families were separate descriptive checks. Circuit S changed the raw scores there from 0.4538 and 0.4514 to 0.3977 and 0.3962, respectively. A labeled aperture S fit gave 0.3387 and 0.3365. That ordering failed to carry back to circuits. There, circuit S gave 0.1330 and aperture S gave 0.1478.

## Inspect or repeat

From the source root, the two analysis commands need NumPy and the released records. They recheck the inputs and compare all resamples, temperatures and tables.

~~~sh
python -m experiments.temperature.analyze results/temperature --check
python -m experiments.temperature.standardize results/temperature --check
~~~

For the full run use the [training dependencies](../../docs/reproduce.md#set-up) and a C++17 compiler. The released numerical model files are sufficient. No model download or further gradient updates are needed.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=work/new-confidence-study
python -m experiments.temperature.data "$run"
python -m experiments.temperature.collect fit "$run"
python -m experiments.temperature.collect test "$run"
python -m experiments.temperature.analyze "$run"
python -m experiments.temperature.standardize "$run"
~~~

Run on the archived directory with `--check` for exact comparisons on the reference stack. Save new runs separately if using different numerical libraries. `collect test` can also reconstruct one cohort, for example `--cohorts homometry`.

Each [trajectory file](../../results/temperature/records) indexes policy, reader seed, system, budget, arm and hidden row. The last dimension of `traces` gives up to four test indices padded with −1. `live` and `proposal` are sixteen-bit sets. `truth` indexes identified, ambiguous and unresolved in that order. `logits` retains the three raw scores. `separator` and `accepted` check the proposed verdict against the evidence. The [cumulative results](../../results/temperature/tables/summary.csv), [per-seed results](../../results/temperature/tables/per_seed.csv) and [confidence bins](../../results/temperature/tables/bins.csv) distinguish incorrect verdicts from failed submissions.

The [physical and neural replay](../../tools/temperatureplay/README.md) rebuilds the responses and forward passes. The [statistical replay](../../tools/temperaturecheck/README.md) reconstructs warranted claims and refits temperatures in separate code. Both are checks within the project.
