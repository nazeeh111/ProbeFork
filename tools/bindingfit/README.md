# Reconstructing how the certificate policies were trained

Two different third tests can each identify the same row. Counting that row once and counting the two successful completions can lead to different controls. This checker tests the choice in the [study plan](../../experiments/binding/PROTOCOL.md), then reconstructs the inputs, sampling, policy gradients and optimization. It uses the five-test training population only.

[Replay receipt](receipt.json) · [Integer check](geometry.json) · [Control results](controls.json) · [Corrupted pilot checks](tampering.json)

All 80 reconstructions from the original seeds matched the released training and checkpoint arrays by shape, scalar type and SHA-256 of the tensor data. This is an independent implementation inside the same project. The team used the same computer, random number primitives and PyTorch arithmetic for this full replay. Deployment and transfer are tested separately.

## Start with the integer check

Run from the repository root with Python 3.11 or later.

~~~sh
python -BS -m tools.bindingfit.geometry
~~~

The [direct enumeration](geometry.py) needs only the standard library. It decodes the [five-test census](../../probefork/data/strict.tsv.gz), retaining only the 1,560 records with 16 names. Each has two settings. There are 161,280 ordered pairs after applying the multiplicities.

For a proposed pair of tests, mark the names that each possible third test could identify. Group the marks by the first two readings and call each cell count $H$. There are three completions of the chosen pair. One name can receive several marks.

| Does at least one proposed pair have different statistics on the two settings? | Representatives | Ordered pairs |
|---|---:|---:|
| Distinct names in the union of the three sets | 1,536 | 158,976 |
| Total number of marks over the four cells | 0 | 0 |
| Allocation of the marks to the four cells | 1,560 | 161,280 |

The middle row follows from profile matching. Sum the number of singleton cells of each of the three fixed triples. Matching those numbers says nothing about how many names repeat across triples. Keeping the union counts would let a proposed control distinguish the settings on **69/70** of the training mass. The protocol uses the totals and tests the additional information from the allocation. A difference in inputs by itself need not imply different actions.

As a second control, the same code computes the exact return of a policy choosing uniformly among informative actions. Multiply each level's probabilities by 60, which is divisible by every possible nonzero action count. At a singleton, carry the remaining weight without paying for another purchase. The [integer results](geometry.json) give **1,391/9,600** certification and **6,287/2,100** purchases per trial, with the training population weighted by its multiplicities.

## What the experiment exposed to each learner

The 16 optimization seeds each draw 512 batches of 32 weighted representatives. Both instruments are presented. All five methods use the same draws at a given seed. The common schedule contains **262,144 pair draws**. Individual seeds reach between 1,555 and 1,560 of the 1,560 representatives. The union across seeds reaches all of them.

| Procedure | Updates | Integrated menu expectations | Sampled episodes | Actual sampled purchases | Sampled successes |
|---|---:|---:|---:|---:|---:|
| Joint | 8,192 | 524,288 | — | — | — |
| Marginal | 8,192 | 524,288 | — | — | — |
| Total | 8,192 | 524,288 | — | — | — |
| Sampled | 8,192 | — | 524,288 | 1,571,195 | 103,094 |
| Partner | 8,192 | — | 524,288 | 1,571,162 | 102,829 |

Each integrated presentation takes an expectation over all 16 names and every permitted sequence of actions. The sampled methods share a name within a pair. Together their common draw schedule reaches 24,924 of 24,960 possible combinations of representative and name, counting repeated draws once. Sampled stops at two purchases in 1,669 episodes and Partner in 1,702. All other sampled episodes use three purchases. These counts describe training exposure while the policy changes. They do not measure transfer.

The first three procedures see successively less information only at the opening. Marginal keeps **both** one-reading margins. They differ between the arms on all 1,560 training representatives. Total removes them both. The comparison between Joint and Marginal measures the extra association in the full two-reading cells, conditional on already supplying both margins. Neither contrast isolates the effect of giving only the opening test's own margin.

## Verify the fits

Install the training dependencies from the project root. The main comparison and the control suite require NumPy and CPU PyTorch. These commands leave the distributed results untouched.

~~~sh
python -m pip install '.[train]'
python -B -m tools.bindingfit.controls results/binding
python -B -m tools.bindingfit results/binding
~~~

The [controls](controls.py) check the network and reject deliberate damage. The [full command](__main__.py) redoes all 80 fits from their original seeds. It checks all 40,960 updates, compares every saved training array including the two gradient snapshots, and compares all 43,200 final parameter values. The first update also receives a separate derivative calculation, covering another 43,200 scalars. Use the optional positional path to verify a different training directory. The design, schedules and training results must have the same format as [the released study](../../results/binding).

The full check assumes the reference arithmetic. The original run used Python 3.12.13, NumPy 2.5.5, PyTorch 2.15.0 and a single CPU thread on Apple silicon. Differences in linear algebra kernels, elementary functions and initialization can matter for bitwise replay. The checks on the integer witnesses avoid these dependencies.

### Shorter and resumable checks

~~~sh
python -B -m tools.bindingfit --quick
python -B -m tools.bindingfit --cache work/binding-refits
~~~

The quick path checks the archived arrays against the recorded fingerprints, recomputes the first gradient of every fit without automatic differentiation and replays sampled tests against the actual names. It skips the subsequent optimizer steps. The second command does the full replay, saving a digest record only after each completed reconstruction. Start with a fresh directory or reuse only private records produced by a trusted local run. The cached records carry the reconstructed tensor digests, seed, method, software versions, random stream fingerprints and reconstruction source digests. Metadata mismatches stop reuse. Cache validation assumes you trust the original files. Use a new directory for a fresh reconstruction.

To separate the independent replay from inspection of the saved training results, run the following two steps.

~~~sh
python -B -m tools.bindingfit.optimizer work/separate-reconstruction
python -B -m tools.bindingfit --cache work/separate-reconstruction
~~~

For the recorded replay we used this two-step procedure with a separate local directory. The first step reads the plan and the training projection. It computes all checkpoint and trace fingerprints without opening a study fit. The second step regenerates the draws and initial weights, checks that the cache matches the current code and inputs, and compares the reconstructed arrays to the published evidence.

### Isolating the files used during reconstruction

For a fresh directory with no existing outputs, run the following commands.

~~~sh
python -BP tools/bindingfit/isolated.py work/binding-isolated
python -B -m tools.bindingfit results/binding --cache work/binding-isolated/refits
~~~

The [standalone script](isolated.py) copies eight files into a new directory. These are the plan, the compressed five-test census, two package initializers and four modules for the population, sampling, network and optimizer. It runs the optimizer there and records file-open events from Python. Within the project it permits these inputs, the calling script itself, the output directory and installed packages. It rejects unexpected project files and imports of either the simulator or the study. The first command prints input digests and file-open counts. Exact counts can vary by runtime. The [isolated run](isolated.json) reproduced all 80 sets of fingerprints and generated the same [verification receipt](receipt.json).

The five-test census contains additional sizes. The parser checks the first field before decoding any response words and uses only size 16. The script provides a check on file access through Python. It cannot monitor arbitrary native file access or prove that benchmark design was blind to earlier studies.

### A second check without PyTorch

~~~sh
python -B -m tools.bindingfit.numpyfit results/binding
~~~

This [NumPy check](numpyfit.py) starts from the archived initialization. It regenerates the sampling schedule and computes the network, derivatives, norm clipping and both bias-corrected Adam moments directly. It never feeds a recorded reward, gradient or parameter from a later update back into the simulation.

The default cases are all five fits at the first seed, 23101, plus the three Sampled fits in which gradient clipping changed an update. The latter cases were chosen after examining the norm records. These are software checks. They do not add seeds to the experiment.

**Seven of the eight [NumPy reconstructions](numpyfit.json) met the numerical criterion.** All 163,840 sampled histories, moving baselines and credit multipliers agreed exactly. All six clipping events recurred. For other comparisons the absolute tolerance was $10^{-8}$, except for the first gradient at $2\times10^{-12}$.

The Total fit at seed 23101 exceeded tolerance. The first discrepancy above threshold occurred in the gradient norm on update 220. The maximum errors were $1.78\times10^{-7}$ in norm, $1.41\times10^{-7}$ in a menu expectation, $7.37\times10^{-9}$ in batch loss and $1.52\times10^{-6}$ in a final weight. The last comparison is made only at the end of fitting. The files use zero-based update indices. We did not substitute any NumPy-produced weights in the study.

This diagnostic reports every violation. Add `--strict` for a nonzero exit if any path exceeds tolerance. On the reference machine the strict check fails for the reason above. The `--all` option extends the diagnostic to all 80 fits. The numerical results here cover the eight specified cases. The 80-fit comparison uses PyTorch for its numerical kernels.

For an integrated update, the code computes a success count conditional on each legal choice. Subtracting the local policy mean gives a centered count. The derivative of the negative expected reward with respect to the choice logit is the negative centered count times the probability of the action prefix through that choice, divided by the number of menus and the number of names. Counts already sum over possible answers. The control suite compares this computation to literal path enumeration on the early-stop toy, a second toy and a real training pair. For sampled updates, the code traces the actual answers and differentiates the log probability of the selected tests.

### Distinguishing gradient errors from accumulated numerical differences

~~~sh
python -B -m tools.bindingfit.anchors results/binding
python -B -m tools.bindingfit.anchors results/binding --method sampled --seed 23106
~~~

The [local checks](anchors.py) compare the NumPy derivatives against PyTorch **at the same weights** at each of the 512 updates. They also drive a separate NumPy Adam calculation with the exact sequence of clipped PyTorch gradients, carrying its own parameter and moment values forward. This separates the calculation of a derivative from the change in later derivatives caused by earlier parameter differences. Each checked PyTorch trajectory must reproduce its original training losses, rewards, gradient norms and final checkpoint exactly.

We ran these checks after seeing the NumPy discrepancy. We included Total at seed 23101 and the Sampled fit with four clipping events, seed 23106. Across the [two runs](anchors.json), the maximum absolute error in a gradient component was below $1.73\times10^{-15}$. The largest parameter discrepancy under identical Adam inputs was below $2.23\times10^{-15}$. The evidence is consistent with small numerical differences growing when each implementation uses its own current weights and gradients. These checks do not establish that the resulting policies would make identical deployment decisions.

### A legal trajectory that the trained policy did not take

Use the eight-update pilot excluded from the study. Choose fresh work directories to retain both the pilot and the three deliberately damaged copies.

~~~sh
python -B -m experiments.binding.train work/binding-pilot --pilot
python -B -m tools.bindingfit.tampering work/binding-pilot work/binding-corruptions
~~~

The [test](tampering.py) first reconstructs the unaltered pilot and checks all its weights and histories. In each altered copy it updates the local file digest. The original score, cost, norms, baseline and training summaries still pass inspection. In one copy the test replaces a sampled history 3, 4, 2 with the legal order 3, 2, 4. In another it reverses the last gradient vector. In the third it moves a single weight to the next representable float. Optimizer replay rejects all three at the [corresponding affected arrays](tampering.json). The pilot and its mutations are software tests only.

## Why this tests more than a second call to the trainer

- [Population](population.py) represents each instrument by a binary indicator of its complete words. Matrix multiplication against the indicators of all three-reading patterns gives group sizes. The checker tests both lower-order laws and all indexed profiles. It reconstructs the allocation tensor and compares its digest and the order of the names with the direct enumeration.
- [Sampling](streams.py) expands the census weights into a bag of representative indices. From raw PCG64 output it draws bounded tickets by integer rejection, maps raw uniform fractions to independent Gumbel noise and checks the recorded schedule. The two arms share the name and receive separate action noise.
- [Scoring](net.py) draws all parameter tensors anew. Each shared affine map is evaluated directly. The three opening views mask different parts of the association between readings and marks. The later decisions retain the same features. Total's complete opening inputs are tested for exact equality across arms.
- [Optimization](optimizer.py) uses either a softmax expectation over all histories or a sampled score-function update. The latter gives both arms the same baseline and uses reciprocal assignments for partner credit. The independent implementation uses the same underlying PyTorch numerical kernels and Adam implementation as the study.
- [Literal histories](literal.py) enumerate available purchases from actual surviving words. A leaf contributes its terminal mass times the sum of the log-policy derivatives on its path. Branches end on singletons. A separate [NumPy calculation](backprop.py) computes the network derivatives with explicit affine, SiLU and pooling adjoints. At the first update of each fit, all 540 clipped components must agree to absolute tolerance $2\times10^{-12}$.
- [Joint trajectories](pairlaw.py) enumerate both arms' action paths conditional on one hidden name. Their probabilities multiply because the action draws are conditionally independent. Summing the paired score derivatives over this product law agrees with the integrated gradient before clipping. This checks the expectation identity in finite examples. It says nothing by itself about variance or final performance.
- [Training records](records.py) recover the live sets from the sampled rows and purchased tests. This checks the legality of every action, any early stops, terminal rewards, moving baselines and partner assignments. The checker only verifies that recorded CPU and elapsed times are finite and positive.

## Why the independent action draws matter

For the idealized softmax distribution, fix the current policy and let $Z$ specify the two instruments and the sampled hidden name. Let $S_i$ be the gradient of the log probability of the purchased sequence on instrument $i$, and $R_i$ its reward. With the pre-update baseline $b$ fixed, the expectation of the subtracted term vanishes.

$$
\mathbb{E}[S_i(R_j-b)\mid Z]
=\mathbb{E}[S_i\mid Z]\,\mathbb{E}[R_j-b\mid Z]=0 .
$$

The product uses conditional independence of the action draws. The zero follows by differentiating the sum of the trajectory probabilities. No step requires independence of the two rewards after averaging over names. The equality applies before gradient clipping and the Adam update.

The unit norm cap mattered in **6 of 8,192 Sampled updates**. Four came from seed 23106, one from 23112 and one from 23116. No other fit reached the cap. These are counts of clipping events during the observed optimizations. They give no measure of the bias that clipping or adaptive moments could introduce in expectation.

The [control results](controls.json) cover 30 finite differences in score space and 36 in parameter space, 119,880 comparisons after relabeling, and ten adversarial changes. The conditional joint-law checks use 22 complete path pairs in an early-stop toy, 456 in a second toy and 49,376 on the first actual training pair. These are probability-weighted paths in a diagnostic calculation. They do not add episodes to the experiment.

The comparison tests a structured representation derived from the public prediction matrix. A singleton is already certified. For two survivors a final separating purchase resolves both. For a larger cell it can certify at most one, and doing so is possible precisely when $H>0$. Thus the full representation already permits an exact analytical planner. Learning how to combine the statistics is a distinct question from constructing them. The [deployment checks](../bindingreplay/README.md) assess decisions on the test populations separately.
