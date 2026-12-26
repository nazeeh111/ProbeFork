# Can a learned experiment use the association between certificates and readings?

## Question and timing

This is a prospective comparison on already studied finite populations. It follows the [five-test size comparison](../strict/PROTOCOL.md), its [failed credit replication](../confirmation/PROTOCOL.md), the [six-test evaluation](../namedsix/PROTOCOL.md) and the [incidence network](../incidence/PROTOCOL.md). We know the existing policy scores, census weights, named opening conflicts and exact optima. We inspected structural counts before designing this experiment. The five-test training pairs have equal numbers of successes per fixed triple. They can have different numbers of *distinct* possible winners over a union of triples. Our score input counts each winning combination of name and triple separately, which restores equality of the totals. A geometry screen also found six-test examples where projecting fixed successes onto just one reading still leaves the two instruments indistinguishable.

We fix the following local protocol before fitting the new policies or scoring them on held-out menus. This is not a blind benchmark competition or an external registration. We will include failures, every specified seed and every comparison. No checkpoint selection, tuning from evaluation results or adaptive enlargement of the seed list. Engineering checks can use size-16 training records and a separate pilot seed 233. Should a defect affect scores, keep the initial records, explain the correction and redo the affected runs.

The question concerns the opening of a three-purchase experiment. Can a learned policy whose input retains how fixed successes fall into two-reading cells beat **every** policy required to take a common first step, even if the latter can use unrestricted optimal continuations? Do the second reading and first reading associations each matter? How much does training add to the initialized architecture?

## Available evidence and ceiling

Each trial exposes one known binary response table, one prediction vector per possible name. All full words are distinct. The apparatus samples a uniform hidden row. Only purchased answers are revealed. Each graded purchase must split the current survivors. On a singleton, or after three purchases, an exact reader reports either a singleton or a witness of unresolved alternatives. Certification earns one, otherwise zero.

For every distinct triple of test indices, mark the names its readings would identify. This calculation is a census of fixed experiments. For a proposed opening j and each different test a, sort names into the four possible answer cells b,c. Let n be each cell size and H the number of pairs (name in that cell, third test) for which the fixed triple would identify that name. A name can contribute more than once. Include the total H over the four cells for each ordered pair. These numbers use only the supplied table. They do not use the sampled row, paired instrument, point of disagreement, optimal tree or forced test scores. Count the cost of computing them separately.

The full statistic is sufficient for exact planning. Given n at most two, a remaining purchase can certify n names. Given n larger than two, it can certify one iff H is positive. Add across second answers, maximize over second choices, and add across first answers. Compare to this classical formula and to an independent exhaustive planner. This strong prior is intentional. Any positive result concerns learning to use an explicitly preprocessed table of possible fixed certificates. It cannot establish a computational saving over the analytic policy or discovery of a physical law.

## Intervention

The three opening interfaces have equal tensor shapes. Write N for the population and T for the number of possible third tests. For a given ordered pair define the total H and its two families of margins, grouped by the reading of j or a alone.

* **Joint** supplies the actual cell H, both margins and the total.
* **Marginal** keeps the two actual margins and the total, replacing cell H by n times the total divided by N.
* **Total** replaces both margins too, assigning each the total times the corresponding fraction of names. It sees only the four sizes and the total.

Apply these definitions before any nonlinear encoding. Use zero for absent readings, and give every condition N implicitly through the sizes. All three policies see identical types of information after the actual opening. At two remaining purchases use n and true H on each potential answer of the next test. At one remaining purchase use only the predicted sizes of the two final groups. No per-name features, indices or position embeddings enter the network. Sum or average learned messages over counterfactual readings and possible next choices. Use separate heads at the three horizons. There is no adaptive maximization inside the learned scorer.

Before interpreting any learning results, verify that Total has identical root observations and tied maximizing actions on both arms for **all** paired records, including training. Holding a single tie priority fixed then forces a common opening. Test invariance under relabeling names, permuting tests and complementing columns. Record how often the other observations coincide. Verify that final decisions, evidence and costs agree for rows with identical observations. The benchmark knows which tests are informative because that information is computable from public inputs.

## Populations

Use the [five-test support records](../../probefork/data/strict.tsv.gz) and the [named six-test records](../../probefork/data/named.tsv.gz), with their ordered-pair multiplicities. No fitted model can load held-out response tables during training. The training distribution comprises the 1,560 size-16 representatives, representing 161,280 ordered pairs. Use the same two configured circuits per draw, with hidden rows aligned on the common ordinary tests. The experiment uses exact compiled responses.

The primary endpoint is direct, three-decision certification over **all 1,520,640 ordered six-test pairs**, 150 representatives, both instruments, all uniform names and all 720 common priorities for breaking ties. The batch identities match by name on these pairs. The candidate count, test count, distribution of table structures and strength of matching change together. This population was selected for incompatible openings. Symmetry copies are not independent replicates.

Report the four remaining five-test sizes separately and together by ordered-pair weight (195,072 pairs), all 120 priorities. Training size is a diagnostic only. Also report the seven-test 38-name pair as an illustration, outside all aggregate estimates.

## Training

Train from scratch using CPU float64. Use a small neural network with SiLU hidden layers of width 12. For the opening, transform each cell's feature vector through a linear layer and SiLU, sum the two second answers, apply another linear layer and SiLU and mean-pool over all possible second indices excluding the first. Transform through a hidden layer and scalar readout, then sum the two first answers. At the second and last stages transform each possible answer separately, sum the answer embeddings and use a learned scalar head. Use two smooth size coordinates n/(n+1), n/(n+4). For the first two stages add H/(1+H) and H/(2T). At the opening add the two margins divided by 4T and the overall total divided by 8T. Mask nonsplitting tests after scoring. Keep all budgets and axes the same across conditions. Archive model sources and parameters.

Run all seeds 23101 through 23116. Within a seed use the same random initialization, 512 Adam steps at 0.005 with default moments and epsilon, no weight decay, global gradient norm cap one. Use no entropy bonus. Each update draws 32 weighted training representatives with replacement. Present both arms. Regenerate all draws from NumPy's default generator from 8100000 plus the seed, and preserve indices, rows and noise fingerprints. Use PyTorch's CPU seed equal to the optimization seed for the model. One seed provides one unit of optimization uncertainty.

* **Joint, Marginal, Total** use the exact policy gradient of expected terminal reward under the current softmax policy for each of the 64 menus in the update. Integrate all answers and all legal actions by summation. The terminal rewards come from the actual fixed triples and row prior. There is no optimal-action supervision or maximization over future choices in this update.
* **Sampled** uses Joint inputs and a conventional Monte Carlo policy gradient. Each pair shares a uniform hidden row. For each arm and step take independent standard Gumbel action noise. Sum log action probabilities over purchases. Multiply by own reward minus a moving baseline, initialized at 0.5 and updated after each step of the optimizer by moving 0.05 of the way to the mean reward. Keep sampled actions, rewards and actual purchase counts.
* **Partner** uses the same architecture, inputs, schedule, rows and independent noise as Sampled. Subtract half the other arm's centered reward from each multiplier, with no gradient through these rewards.

Evaluate the same tensor of possible decisions in every mode before sampling or integrating. These controls match menus, updates, neural input shapes and parameters. Report measured CPU time and separate actual episodes, analytic expectations and table presentations. Never treat a weighted sum over leaves as independent interactions.

## Decisions, comparisons and statistics

At deployment maximize learned logits on informative actions. Round each legal logit to the nearest multiple of 0.000001, ties to even. Use one uniform priority permutation for all ties throughout a tree and the same permutation for its partner. Do not plan online with the learned score. Stop on a singleton. Integrate the choices over all priorities rather than resampling. Report the untrained Joint network at each seed. Cross the opening views on each of the five fitted networks, leaving later choices unchanged. The native view of a fit is the one used in training.

For the named six-test population the four primary contrasts are the mean direct certification of Joint minus

1. the best shared first test with optimal continuations, calculated separately for each pair,
2. Marginal trained and deployed with its own view,
3. Total trained and deployed with its own view,
4. initialization deployed with Joint inputs.

Draw one matrix of paired optimization seed indices with `numpy.random.default_rng(240327).integers(0,16,(50000,16))`. Use the same indices for all contrasts. Give two-sided percentile intervals with individual coverage 98.75%, linear interpolation, and signs by seed. A contrast passes its directional criterion iff its lower endpoint is strictly positive. Do not infer that exceeding the ceiling was established if the estimate or the opening with optimal continuation alone exceeds it. Report all contrasts. These intervals condition on the finite populations, training distribution and hyperparameters. No population resampling or claim of equivalence.

For every method also report the success attainable with its opening and optimal continuation, mean purchases, how often the opening changes between instruments, and how often both openings are optimal. For paired sampled credit give a descriptive paired 95% interval against ordinary sampled credit using the same matrix. Treat all cross-view comparisons, separate sizes, classical comparisons and learning-curve diagnostics as descriptive. Include random informative choice, best fixed triple, greedy entropy, entropy with optimal final choice, one-step rollout of the latter, a rule maximizing total fixed witness counts, the exact policy and the shared-opening ceiling.

Reconstruct training and held-out statistics independently, including legal masks, action ties, gradient arithmetic, paired assignments, census weights and the analytic baseline. Keep the earlier five- and six-test studies unchanged.
