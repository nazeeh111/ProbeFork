# How much circuit structure does transfer require?

[Study design](PROTOCOL.md) · [Training records](../../results/structure/tables/training.csv) · [Scores](../../results/structure/tables/summary.csv) · [Contrasts](../../results/structure/tables/contrasts.csv) · [Independent deployment](../../tools/structurecheck/README.md)

**Random binary tables almost matched circuit training on fresh aperture pairs.** With the same search algorithm and three fitted parameters, removing the setting variation during training caused a much larger change. This last intervention creates an unidentifiable direction in the score. The results refer to one architecture, four specific training pools and a population selected for conflicting first purchases.

The [follow-up on new apertures](../extension/README.md) changes a single direction of the fitted utility without changing any Fixed training score. The large deficit almost disappears. The [refit receipt](../../tools/structurefit/receipt.json) covers all 192 training runs.

## What is held fixed?

On each trial a specimen has a uniform name among sixteen. The calibration is one of two equally likely settings. The agent can buy three of seven binary measurements. It can use all response predictions and simulate future branches. An exact reader awards an identification if every world consistent with the transcript has the same specimen name. All policies receive this search structure and verification rule. A correct identity can leave the setting unknown.

We generated 1,024 circuit systems and derived three interventions on the inputs. The studies share problem dimensions and policy features. Each algorithm uses the same initial heads and matched random streams in all four conditions.

| Training pool | Responses supplied |
| --- | --- |
| Circuit | Two actual settings of the circuit simulator |
| Shuffle | Independently permute names for each test with the same permutation in both settings. Per-test cross-setting counts survive. Cross-test correspondence can change. |
| IID | Draw independent fair bits for the first table, copy it and replace one column with new fair bits conditioned on changing that column. No gates, matching filter or optimum labels enter. |
| Fixed | Repeat the first circuit setting. Both labels remain and the calibration can no longer change a reading. |

IID still supplies aligned names, one varying column and a structured decision problem. Fixed also changes the possible histories, rewards and early stops. Neither comparison isolates every property of a physical simulator.

## What happened?

We ran all eight combinations of four inputs and two optimizers for 24 seeds each. Plan integrates over the complete action and outcome distributions. Sample uses sampled REINFORCE. Each run makes 384 Adam updates of 32 presentations. All 192 fits were closed before scoring on 320 new optical pairs drawn from 1,134 candidate banks. As in the [earlier study](../placement/PROTOCOL.md), a pair is eligible only if its two arrangements have disjoint optimal first choices. Two copies repeats every setting label while preserving all physical predictions and prior masses. Both deployments count the same original trials.

| Policy | Input | Identified | Two copies | Purchases | Switch | Certified signs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Plan | Circuit | 35.737% | 26.917% | 2.9982 | 99.43% | 24/24 |
| Plan | Shuffle | 35.738% | 26.921% | 2.9982 | 99.40% | 24/24 |
| Plan | IID | 35.726% | 25.009% | 2.9983 | 99.14% | 24/24 |
| Plan | Fixed | 13.570% | 12.219% | 3.0000 | 44.21% | 0/24 |
| Sample | Circuit | 35.545% | 29.768% | 2.9993 | 96.85% | 24/24 |
| Sample | Shuffle | 35.553% | 29.551% | 2.9993 | 96.95% | 24/24 |
| Sample | IID | 35.540% | 30.162% | 2.9993 | 96.80% | 23/24 |
| Sample | Fixed | 12.203% | 12.027% | 3.0000 | 42.07% | 0/24 |
| Untrained | — | 12.849% | 11.961% | 2.9171 | 23.16% | 0/24 |
| Hand | — | 35.752% | 35.557% | 2.9979 | 99.69% | 1/1 |
| Flat | — | 23.262% | 20.605% | 3.0000 | 0.00% | 0/1 |

Purchases, switches and sign certificates refer to the original labels. Switch is the fraction of instrument pairs on which the first purchase differs between arrangements. A [sign certificate](../../tools/leafproof/README.md) concerns the thresholded score on all possible cells with two settings. Smooth search depends on magnitudes. The exact reader verifies submitted identities independently of either the sign or the score. The untrained head uses each seed's initial weights. Hand and Flat are analytic controls.

On the new cases the public optimum is 7,324 / 20,480 (35.762%). A shared first purchase and optimal individual continuations allow 6,673 / 20,480 (32.583%). Plan trained on Circuit fell 122 identifications short of optimal over the 491,520 seed-by-trial combinations. The hand score missed two of 20,480 without fitting. Neither the near-optimal learned score nor a high switching rate implies that the agent learned gate-level physics.

## Eight specified contrasts

Entries are percentage points. Each comparison uses control minus Circuit at one copy. The interaction is the change in the IID-minus-Circuit difference from one to two copies. The final column asks whether the entire interval lies within ±1/512 in probability (±0.1953125 points). This tolerance was chosen before the study and is descriptive.

| Optimizer | Control | Difference | 99.375% interval | Positive / negative seeds | Within tolerance |
| --- | --- | ---: | ---: | ---: | ---: |
| Plan | Shuffle | 0.0010 | [−0.0058, 0.0110] | 5 / 4 | Yes |
| Plan | IID | −0.0110 | [−0.0352, 0.0094] | 9 / 11 | Yes |
| Plan | Fixed | −22.1674 | [−23.0756, −21.2772] | 0 / 24 | No |
| Plan | IID interaction | −1.8974 | [−2.7241, −1.1125] | 0 / 24 | — |
| Sample | Shuffle | 0.0081 | [−0.0528, 0.0710] | 12 / 11 | Yes |
| Sample | IID | −0.0045 | [−0.0772, 0.0574] | 11 / 12 | Yes |
| Sample | Fixed | −23.3423 | [−24.3588, −22.3176] | 0 / 24 | No |
| Sample | IID interaction | 0.3982 | [−2.5280, 3.2889] | 14 / 9 | — |

The Shuffle and IID intervals lie inside the declared band for both optimizers at one copy. A null effect is not established. Even small average differences can change individual diagnoses. For Plan, IID gains 436 trials and loses 490 when compared with Circuit. For Sample it gains 2,079 and loses 2,101. See [all gains and losses](../../results/structure/tables/gains.csv).

The label control separates the methods. The Plan interaction is −1.8974 points and negative on all 24 seeds. The Sample interaction spans both signs. The trained policies are sensitive to a redundant description. The difference between the two interactions is outside the specified family of contrasts. We make no claim about it.

The [20,000 paired crossed bootstrap draws](../../results/structure/bootstrap.npz) resample complete systems and optimization seeds independently while keeping both arrangements, all names, inputs, policies and label copies paired. The two-sided percentile intervals use a Bonferroni adjustment for eight comparisons. They are approximate, conditional on the four realized training pools and the evaluation generator. Neither the training libraries nor the screening procedure are resampled. No prevalence estimate for ordinary laboratory instruments follows.

## What does the Fixed control identify?

Write $s$ for the number of surviving worlds and $n$ for the number of names. The preactivation is $a/s + 2b(s-n)/s + c$. For Fixed data it simplifies to $a/s + b+c$. A training observer cannot recover the separate coefficients from scores alone, even with all possible counterfactual histories. The hand score $(3,1,-2)$ and flat score $(3,0,-1)$ agree throughout training but achieve 35.752% and 23.262% on the actual test population. [An analytic pair](../../tools/fixedscore/README.md) goes further. Correct binary signs in deployment still allow smooth optima that identify every attainable case or none.

The [follow-up](../extension/PROTOCOL.md) tests a specific way of selecting the missing coefficient direction. Its choice was motivated by the results above.

## Repeat the study

From a checkout with the [training dependencies](../../docs/reproduce.md#set-up), first recheck the released decisions and inference. The independent scripts use a second training implementation and a second search and resampling implementation.

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.structure.evaluate results/structure --check
python -m experiments.structure.analyze results/structure --check
~~~

For a fresh run, use a new directory. The sampler checks 53 preceding catalogs and adds the derived training pools to the exclusions before drawing optical pairs.

~~~sh
run=work/new-structure
python -m experiments.structure.data "$run"
python -m experiments.structure.train "$run"
python -m experiments.structure.evaluate "$run"
python -m experiments.structure.analyze "$run"
~~~

To split the training, supply nonoverlapping `--seeds` lists to `train`. Resume using the same arguments. The trainer verifies the schedules and all existing records. After all blocks, run `python -m experiments.structure.train "$run" --close`. Elapsed times are recorded per fit and will vary. The 96 Plan fits used 284.24 summed CPU seconds and the 96 Sample fits 251.23 seconds on the reference machine, excluding generation, projection, evaluation and rechecks. Each method saw 1,179,648 presentations. Sample executed 2,359,296 episodes with 7,069,147 purchases. Matched update counts do not imply equal compute across optimizers.

The [deployment arrays](../../results/structure/deployment) store both arrangements, the complete policy roster, root priorities, trees, terminal sets, spent counts and proofs. For each world, the three base-eight digits of `record` give the purchased test indices plus one, with the first purchase in the low digit and zeros for unused purchases. Recover the reading from the indexed bit of `columns`. The [independent refit](../../tools/structurefit/README.md) and [deployment check](../../tools/structurecheck/README.md) document shared dependencies and comparison limits.
