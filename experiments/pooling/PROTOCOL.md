# Can a policy value its own follow-up measurements?

## Timing and scope

This is a prospective follow-up within the project, after the negative comparison to the shared-opening ceiling in the [binding study](../binding/PROTOCOL.md). Under the five-to-six test transfer most loss was at the opening. The old network averaged the embeddings of all possible second tests, although it usually knew how to pick a good one after seeing the actual first answer. We will change the aggregation of those tests. This question and the new population design were informed by previous results. No fitted policy has been scored on either new seven-test population. The plan is local and has no third-party registration.

This is a deliberately narrow experiment on an engineered input. Fixed triple success counts already suffice for an exact classical rule. We do not claim that a neural network is needed or that these inputs arise for free. The question is whether a change in the computation over those inputs improves transfer at identical parameter and update counts. All variants use only the prediction matrix of the current instrument. No policy observes the hidden name, the other setting, the changed position, any oracle action score or a target action. A deterministic reader provides the verdict.

## Evaluation populations fixed before fitting

**Primary** — 192 new instrument pairs with seven tests and 34 equiprobable names. Each setting of each pair gets equal mass. The two settings agree by name on every fixed subset's successes, on every fixed profile, and on labeled reading counts through two. They change only one test, they have disjoint optimal first choices with three measurements and no menu is a signed permutation of another. Exactly 96 pairs have equal adaptive optima. The other 96 have different optima. This artificial balance and conflict requirement make the sample unsuitable for estimating prevalence.

We explored the acceptance rate of several proposal geometries without any learned policy. The retained generator uses the arrangement of six singletons suggested by the known 38-name example. A fresh stream of forty million proposals used C++17 `std::mt19937` with seed 240029. Among 5,611 opening conflicts 205 also had differing values. Keep the first 96 in each stratum that pass the nondegeneracy and uniqueness filters of [population.py](population.py). Exclude equal within-pair fingerprints as well as repetitions. A fingerprint sorts each row's multiset of distances to the full menu and then sorts those multisets, an invariant under signed column permutations and renaming rows. This conservative filter can discard inequivalent menus. The pair collection in `probefork/data/seven.tsv.gz` is a sample, not an exhaustive census.

**Secondary** — 128 fresh single gate networks and 128 fresh single optical instruments, seven tests with 16 alternatives. Each domain uses 64 mechanism and 64 structure draws from its existing generator. For a seed, sample from the union of ordinary and optional distinct binary partitions, with no screening by value or opening. Require distinct full words and no duplicate distance fingerprints across these panels. The base optical menu alone cannot separate the planted homometric pairs. The seven selected probes may include multiple references. The first engineering export called the total width `m`, which the existing Verilog checker reserves for the base width. We changed the metadata key to `width` and checked every other field unchanged. Also report the old named six-test census by ordered-pair weight as a known reference. None of the panels, seeds or settings in these evaluations is used for optimizing the parameters.

| Uncompressed file | SHA-256 |
|---|---|
| Paired TSV | `2a6e6577e82554bde80d686cbf60c0f6bbea3d33a73ff27c4c3b0a26d2f3ab74` |
| Single circuits JSONL | `4a011d50fb2c7ad508f48a4b95a34284a4113bd4e3282971fa822152443e2995` |
| Single masks JSONL | `2448f02581815cc242067a7fafa38bba7fe5969161a043602a84e50ea7f08a0b` |

## Intervention

Keep the entire 540-parameter Joint network, three-purchase rule, exact reader and input preprocessing of the binding study. For each proposed opening $j$, first answer $b$ and prospective second test $a\ne j$, the network computes a 12-dimensional vector $v(j,b,a)$ by summing the two cell embeddings and transforming them with its follow-up layer. The actual second-decision head independently scores the same possible state with scalar logit $s(j,b,a)$. It sees the true sizes and fixed certificate counts on each of the two cells below $a$. The vector supplied to the opening readout changes in five ways.

* **Mean** averages $v$ over the other tests. This is the previous Joint architecture.
* **Eligible** averages over the second tests that split the possible branch $j,b$.
* **Next** weights those vectors by the actual second-decision distribution, the softmax of $s(j,b,a)$ on that same legal set. Gradients flow through the weights. There are no learned parameters unique to this weighting.
* **Opposite** instead weights by the softmax of $s(j,1-b,a)$ over tests legal on $j,b$. The distribution now refers to the other answer while using exactly the same legal indices, embeddings and parameters.
* **Max** takes separate maxima of each of the twelve latent coordinates over other tests. Different coordinates can come from different actions. This supplies a strong aggregation bias for selecting useful opportunities without computing any maximum over true payoffs.

When a branch admits no splitting second purchase, Eligible, Next and Opposite use Mean there. No second action is actually taken there. No extra information about the hidden row enters any variant. The next-step distribution is calculated from public predictions on possible responses. Computing it at the first decision uses more work than simply averaging the embeddings.

## Training and timing

Use 24 fresh seeds 24201 through 24224, training only on the same size-16 five-test pairs with ordered-pair weights. Use PyTorch CPU float64, one thread per process, Adam at 0.005 and global gradient clip one. Initialize all variants of a seed identically. Reproduce the earlier stream recipe using `numpy.random.default_rng(8100000 + seed)`. Draw an array of 512 rows of 32 independent integer ranks, convert by cumulative weights, draw 32 hidden row indices per update and finally independent standard Gumbel action perturbations of shape (512,64,3,5). Present both settings in each update.

All five variants use the exact expected final reward gradient over policies and outcomes, as in the earlier comparison. Add two sampled variants using Next. Sampled uses conventional REINFORCE on the selected trajectories. Partner subtracts half the other setting's centered terminal reward. Share the row, independent action noise, moving baseline rule, workload and epochs as in the binding study. Preserve all 168 fits, predictions at initialization, final parameters, optimization curves and sampled trajectories. Distinguish expected rewards, presentations, sampled episodes, CPU and elapsed time. Equal numbers of updates are not a guarantee of equal CPU cost.

Code pilots may use seed 233 and the training population. No assessment of learned policies on the new populations until the full set of fits is finished. Use the last iterate throughout. Do not increase the number of seeds in response to a result. If a bug affects scores, preserve the initial output and disclose the repair.

## Decisions and comparisons

At deployment round legal logits to integer millionths, ties to even. Take the largest legal score and use a uniform priority across all tests to break ties. Reuse the same ordering throughout the episode and for both members of a pair. Integrate all 5,040 orders on the new populations, all 720 on the six-test reference, and every hidden row. Stop only on a singleton or after three measurements. Report direct success, success with the same opening and perfect continuation, and purchases. For pairs also record switching the opening and choosing two optimal openings. Preserve all predicted maximizing sets, priority-level outcomes or a lossless deterministic replay, hardware times and original public inputs.

Give the best shared opening with optimal continuation, unrestricted optimum, best fixed batch, random priority, greedy entropy, entropy with optimal last choice, the one-step rollout of that last policy, and the fixed certificate total rule. For the seven-test pairs also test the detectability of the changed slot and give the always-changed-opening and best-other-opening controls with optimal continuation. An independent audit before training found that this slot could be picked out by a marginal and a fixed-batch statistic across this support. No identification of the setting from the index alone follows. Individual positional labels do not enter the neural networks.

For the seven-test pairs, the primary estimand is the absolute change in **direct** certification on the entire balanced collection. Use six jointly reported comparisons, with the difference in the order shown.

1. Next minus the shared-opening ceiling.
2. Next minus Mean.
3. Next minus Eligible.
4. Next minus Opposite.
5. Max minus the shared-opening ceiling.
6. Max minus Mean.

Use a shared array of paired optimization-seed indices from `numpy.random.default_rng(240143).integers(0,24,(60000,24))`. Give means, signs and two-sided percentile intervals at individual coverage $1-0.05/6$ using linear interpolation. A directional result needs a strictly positive lower endpoint. The family includes both proposed alternatives. Treat the rollout comparison, the two separate strata, the six-test reference, individual domains, initialization, sampled credit, policy swaps and cost comparisons as descriptive. Give standard 95% paired intervals for the differences from rollout, from each corresponding initialization, and Partner minus Sampled. Report every result even if conclusions conflict.

The intervals condition on the finite test sets. The structured inclusion filters and heavily shared design prevent interpreting collected variants of a geometry as independent scientific discoveries. For the 256 single instruments, additionally give 95% crossed intervals over training seeds and generated systems for Next and Max minus Mean and minus rollout. Resample within each domain and mechanism stratum. Use 20,000 resamples from seed 240144. Give aggregate and domain results.

As a descriptive mechanism check, deploy Next with the trained weights fixed but replace its opening aggregation by Eligible and Opposite. Also deploy Mean with Next weighting and Max with Mean weighting. These reroutings change the computation at the opening only. They do not make claims about convergence or identify unique causes.

## Verification

Repeat the geometry, exact forced counts, slot control and priorities outside of the trainer. Verify actual sampled actions, loss multipliers, initialization, step counts and optimizer results independently. Test the aggregation on complete trees including singleton and empty branches and under permutations and polarity changes. Audit the treatment of gradients through the weighting distribution. Public verification code must not need access to live training state.
