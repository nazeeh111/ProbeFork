# Whose evidence shapes the next measurement?

This local follow-up was motivated by the six-setting example in [the reader analysis](../../tools/readoutcheck/README.md) and earlier experiments with a setting-aware interpreter. The two-setting cohorts were specified and generation started before this record. Training and scoring on them follow the record. Previous studies and the theoretical examples were visible. There is no external registration. The seed-257 development check uses training examples only. Retain all final fits, controls, comparisons and negative outcomes. Record any departure and its reason.

## Question

An uncalibrated device has two possible settings. A uniform setting and a uniform specimen are drawn independently. The seven tests have known predictions for both settings. Six act identically, one can differ. The policy sees both prediction tables with the specimen correspondence, its own purchases and the results. Neither the specimen nor the setting is given. At most three measurements may be bought. Can training on what is provable from the public record help a controller choose better measurements than crediting what an assistant who knows the setting can infer?

An exact program always reconstructs the entire set of surviving worlds (setting and specimen). Define three terminal scores.

* **Specimen** gives one when every survivor names the same specimen, even when two settings are possible.
* **Assisted** gives one when restricting this set to the true setting leaves a single specimen. This information is supplied to the evaluator only after the controller stops. The policy never receives in-episode feedback.
* **Joint** gives one when every surviving world has the same full response word. That is either a single explanation or a provable irreducible class. Members may or may not give the same specimen.

The primary evaluation target is Specimen for every condition. A positive score does not require identifying the setting. All three scores and the number of purchases are recorded. Proving the laboratory interpretation and learning which actions support it are separate tasks. The selection study supplies an exact interpreter.

## Populations

Use [cohorts.json](cohorts.json) in file order. The training pool contains 1,024 circuit systems with 16 names and a shared measurement library of six tests plus one offered test per setting. The primary transfer sample contains 320 positive aperture systems. Additionally evaluate 128 phase, 128 homometric, 128 rewired and 128 adder systems separately. The number of names and budget stay fixed. Take the first eligible distinct systems in each stream. Do not filter by difficulty or assisted or public score. Use the standard generated matched pairs. In particular the two setting-specific complete partitions agree by name, and the new probe refines the base partition. Only the left and right arms are presented.

Use the apparatus and unordered-library exclusion and sorted row-distance invariant of the main study. The 35 earlier compressed catalogs in `previous()` include the primary study, pilot, context pairs and challenges, correspondence, handoff, incentives, incidence and the single-instrument pooling cohorts. Exclude collisions across systems, including previously accepted systems in this study. This is a conservative check on complete tables. Smaller conditional problems can recur. Record generation failures, skips, IDs, columns and raw apparatuses. Re-execute every table before analysis.

## Agent

A state is a set of purchased test indices and their outcomes. Keep the two settings' surviving names aligned. For each candidate test outcome compute the following five counts in that child.

1. Number of surviving worlds.
2. Number of distinct specimens.
3. Number of distinct full response words.
4. Smaller number of survivors in either setting.
5. Larger number of survivors in either setting.

Encode each count $c$ by $(c/32,1/(1+c))$. Also give three statistics computed on the same child using all seven tests. If the smaller side of test $j$ contains $k_j$ worlds there and the child has mass $w$, give the fraction of tests with $k_j>0$, the mean of $2k_j/w$ across all tests and the maximum of those seven ratios. Use zero for empty cells. Model predictions and these features consume no specimen measurements. There are no indices, setting IDs, diagnoses, future action labels or optimal values among the 13 inputs. Report preprocessing cost separately.

Each of three horizons has its own network with a biased linear layer from 13 to 16, tanh, and a bias-free scalar readout. Add the readouts of the two possible outcomes for a test. This gives 720 fitted parameters. Mask choices that do not split the live worlds. Stop when no choice splits or three purchases have been made. The same rule applies even when the specimen could be proved sooner. These are restrictions on the learned controller. The environment permits early submission and all unused tests.

## Seven conditions

Use the same architecture and initialization for every condition. Separate parameters are learned. The four conditions below integrate the stochastic policy's expected terminal score exactly, summing over all 32 worlds and the softmax probabilities of legal test choices. Differentiate the negative mean with no entropy bonus. The optimization receives terminal scores only.

* `specimen` uses the public specimen score.
* `assisted` uses the informed identification score.
* `joint` uses the complete world-class score.
* `masked` uses the public specimen score but replaces the number of distinct specimens at every step by $a+b-ab/16$ before encoding. Here $a,b$ are the numbers of live rows by setting in the child. This is the expectation under an independent uniform relabeling. All other features stay fixed. This tests supplying the alignment statistic throughout training and deployment. It cannot establish that no other feature contains information about the alignment.

The other three use the full input and sampled REINFORCE. For each system draw use one uniform name and run both settings, with independent action randomness between them. Thus each episode has an unobserved setting and the pair always contains one of each. The first two conditions center at an exponential moving mean, starting at 0.5 and updated after each step by 0.95 times the old mean plus 0.05 times the batch reward mean.

* `own` uses the specimen score.
* `informed` uses the assisted score.
* `partner` starts with Own's rule and additionally subtracts half the other episode's centered return from the multiplier of the log probability of the sampled actions. Use the same mean update as Own.

Use one CPU thread and float64 PyTorch. For each of 24 seeds 25101 through 25124 initialize with `torch.manual_seed(seed)` and default linear layers in order of the three purchases. Use 384 updates of 32 systems drawn with replacement per step. Use the NumPy PCG64 generator `default_rng(20000000+seed)`. Draw system indices, then name indices, each as an entire 384-by-32 int64 matrix, then all Gumbel noise in shape (384,32,2,3,7). Use common draws within seed. Sample by maximizing logit plus Gumbel noise. Sum log probabilities on a trajectory, multiply by the centered multiplier and maximize its batch mean. Pad unused draws. No entropy term. Clip the gradient to norm one and use Adam at 0.005 with moments 0.9 and 0.999, epsilon $10^{-8}$, no weight decay. Save the final parameters, the rewards, objective and gradient norms, the first and last clipped gradients and sampled actions, with one set of draws per seed. Both sampled comparisons have the same optimizer steps, episode counts and input shapes. Integrating over a system is different from drawing two episodes. Report CPU duration and exposures without equating the two.

## Evaluation

No test policy scoring until all fits are complete. Check the final untrained and trained parameters, with separate initial inputs for the masked control. Use greedy actions with scores rounded to the nearest millionth, ties to even. Break ties by the same random priority per system across methods and actual decisions. For each transfer cohort use fresh priority permutations of seven tests from `default_rng(250151)` in file order, continuing the stream across the five cohorts. Evaluate every one of the 32 worlds per system. Retain decisions sufficient to replay all trajectories, including early stops. Validate physical predictions on both settings with the separate Verilog and optical implementations. Audit invariance to common row permutation and setting exchange. Require masked features to stay unchanged under independent row relabeling. Ensure agents with the same observations receive the same decisions.

Classical comparisons use public worlds. Include entropy, entropy rollout, a greedy expected cut of distinct-specimen edges, best fixed three tests, and an exact adaptive planner. Include the full-information ceiling with the true setting supplied to both planner and reader. Compare the best available specimen score with the greatest specimen score among *all* trees maximizing the assisted score, first ignoring cost and then at minimum cost. Record the minimum over those maximizers as well. Compare costs over failures as well as successes. As a separate check, take the specimen policy's actual transcripts, assume only the left setting, then only the right setting, and count how often a positive name claim lacks support under the public model. Average the two assumptions. Such an unsupported assertion may happen to guess correctly.

## Outcomes

Use the fraction of worlds permitting a verified specimen identity. The four primary contrasts on the 320 fresh apertures are

1. Specimen minus Assisted.
2. Own minus Informed.
3. Specimen minus Joint.
4. Specimen minus Masked.

Average within-system worlds, then weight systems and training seeds equally. Use 20,000 paired crossed bootstrap draws, drawing 24 seed indices and 320 system indices with replacement, applying the same indices to every method in each resample. Use PCG64 seed 250152, draw the whole seed matrix then the whole system matrix as int64. Use two-sided 98.75% percentile intervals with linear interpolation, requiring a positive lower endpoint for a positive result. Report all four. Other contrasts including Partner minus Own are descriptive. Use 95% crossed intervals for selected secondary comparisons, on the same samples for aperture and on matrices drawn in cohort order for the others. The sampled unit is a full system or a trained run. No claim of independent laboratory replication, real hardware performance or model discovery outside the supplied library.
