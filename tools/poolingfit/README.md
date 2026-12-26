# Checking the learned pooling rules

This directory reconstructs the [pooling study](../../experiments/pooling/PROTOCOL.md) on the five-test training population. It uses the public response census and the fixed seed recipe. It never imports the experiment modules or the simulator. The [deployment replay](../poolingreplay/README.md) covers the separate test populations.

The [isolated reconstruction](isolated.json) and [array comparison](receipt.json) reproduced all **168 fits and 86,016 updates** of the [released training study](../../results/pooling/), including 90,720 final parameter values. A separate calculation compared all 90,720 entries of the initial clipped gradients. These checks establish within-project numerical reproducibility on the reference machine.

Two facts affect interpretation.

* **Mean and Eligible coincide in training.** Both arms of every training pair admit all four other tests after either first answer. In the released fits all 24 pairs of optimization histories and final parameter arrays are identical. A difference in their later decisions can be caused by the eligibility rule applied to new inputs.
* **Different latent maximizing sets can yield the same parameter derivative within numerical tolerance.** Two test embeddings with identical inputs share the same dependence on the network parameters. There is a concrete example below. The checks test the derivative rule directly and compare the optimization traces at full precision.

## Reproduce the checks

From a source checkout, run the two integer checks with Python 3.11 or newer. These need only the standard library.

~~~sh
python -BS -m tools.poolingfit.splits
python -BS -m tools.poolingfit.trace_ties results/pooling
~~~

The [branch census](splits.py) reconstructs the test columns from the 1,560 five-test pairs with 16 names. On every one of the [124,800 proposed second splits](splits.json), both answers occur. Multiplicities give 12,902,400 proposals. This is a statement about the entire training population. It does not say how often each split was used during fitting. The [second check](trace_ties.py) starts from the archived draws and the exact floating-point discrepancies below, then recomputes the corresponding input equivalences from integer response counts.

Use the training dependencies for the remaining commands.

~~~sh
python -m pip install '.[train]'
python -B -m tools.poolingfit.controls
python -B -m tools.poolingfit.ties results/pooling
python -B -m tools.poolingfit results/pooling
~~~

The [full check](__main__.py) reconstructs all 168 fits and compares every saved training tensor, including actions, baseline, multipliers, losses, rewards, gradient norms, the first and last clipped gradients and final parameters where applicable. Each array is checked by scalar type, shape and SHA-256 of its data. It also compares the initialization and regenerates schedule and noise fingerprints. The [record reader](records.py) independently checks report identities, measured purchase counts and success averages. Timing fields are checked for positive finite values only.

For a shorter test, add `--quick`. It checks the recorded files, manually differentiates each first update, reconstructs all sampled live sets, measurement costs and credit, and omits the later optimization steps and the full-run maximum counts.

### Rebuild before reading the study archive

Choose a fresh work directory. The following commands run the reconstruction and comparison separately.

~~~sh
python -BP tools/poolingfit/isolated.py work/isolated-pooling
python -B -m tools.poolingfit results/pooling --cache work/isolated-pooling/refits
~~~

The [first command](isolated.py) copies both plans, the compressed five-test census and the nine required verifier files into an input directory. It counts Python file-open events there and checks that no study modules are imported. The census includes other sizes. Its parser tests the size field before decoding response columns. The file audit also allows the calling script, installed packages and the output directory. Native file accesses can bypass Python events. The audit cannot establish blindness to earlier research.

Use the [direct optimizer](optimizer.py) to resume a previously interrupted computation in a trusted directory, for example `python -B -m tools.poolingfit.optimizer work/isolated-pooling/refits`. Each private cache record covers one finished fit, with identifiers, source and schedule digests, input pins, numerical library versions and reconstructed tensor fingerprints. The cache assumes local files are trustworthy. Start in a new directory to avoid this assumption.

The reference environment used Python 3.12.13, NumPy 2.5.5 and PyTorch 2.15.0, CPU float64 on Apple silicon, one thread. Arithmetic and initialization can vary across systems. This is an independent implementation within the same project. The complete reconstruction shares PyTorch kernels and Adam with the original fit. It also uses the earlier [training check](../bindingfit/README.md) for the census, certificate counts, lower-level random draws, initialization and terminal reward computations.

## How much experience was used?

The shared schedules contain **393,216 pair draws** over 24 seeds. Each draw gives both settings. The sampled methods share a hidden row within each pair and use separate action perturbations. The schedules reach all 1,560 representatives and 24,955 of the 24,960 possible combinations of representative and hidden row.

| Training method | Updates | Integrated menu expectations | Sampled episodes | Actual sampled purchases | Sampled successes |
|---|---:|---:|---:|---:|---:|
| Mean | 12,288 | 786,432 | — | — | — |
| Eligible | 12,288 | 786,432 | — | — | — |
| Next | 12,288 | 786,432 | — | — | — |
| Opposite | 12,288 | 786,432 | — | — | — |
| Max | 12,288 | 786,432 | — | — | — |
| Sampled | 12,288 | — | 786,432 | 2,357,153 | 157,132 |
| Partner | 12,288 | — | 786,432 | 2,357,120 | 157,043 |

Each integrated menu expectation sums over possible names and legal actions. Counting its branches as extra interactions would overstate the sampling budget. Sampled stopped after two purchases on 2,143 episodes, Partner on 2,176. All remaining sampled episodes used three purchases. The unit norm cap applied once each to Sampled and Partner, at zero-based update 173 of seed 24215 and update 494 of seed 24210 respectively. These totals describe changing training policies and cannot be used to estimate transfer.

## Which gradient reaches the second-decision head?

Fix a menu, proposed opening and first answer $b$. Write $v_a$ for the vector message from candidate test $a$. Let $s_{ra}$ be its second-decision logit on answer $r$. Under Next use $r=b$. Under Opposite use $r=1-b$. Always form the legal set $A_b$ on the original answer $b$.

For a nonempty legal set, the routed message is

$$
p_a=\frac{\exp(s_{ra})}{\sum_{i\in A_b}\exp(s_{ri})},\qquad
u=\sum_{a\in A_b}p_a v_a .
$$

Given the upstream derivative $g=\partial L/\partial u$, the two contributions are

$$
\frac{\partial L}{\partial v_a}=p_a g,\qquad
\left.\frac{\partial L}{\partial s_{ra}}\right|_{\mathrm{opening}}
=p_a g^\top(v_a-u).
$$

The logit expression follows from $\partial p_i/\partial s_{ra}=p_i(\mathbf 1_{i=a}-p_a)$. This term sums to zero across the eligible indices. Add it to the usual derivative from the actual second decision. The branch used by the vector derivative stays at $b$, even for Opposite. The logit contribution goes to $r$. Ineligible indices get no weight. If $A_b$ is empty the message is the mean over the other tests and there is no derivative through their priorities.

For Mean and Eligible, distribute $g$ uniformly among the included messages. Eligible falls back to Mean on an empty branch. For Max let $T_h$ contain all other tests maximizing coordinate $h$. Use the equal-share subgradient $g_h/|T_h|$ for each winner. These three variants send no priority derivative to the second-decision head.

The [NumPy adjoint](adjoint.py) applies these equations and the affine, SiLU and pooling derivatives explicitly. The [first-step comparison](check.py) evaluates the exact or sampled loss from [literal action histories](../bindingfit/literal.py). It compares every clipped scalar against the saved gradient at absolute tolerance $2\times10^{-12}$. It repeats the comparison after deleting the priority derivative and recomputing the global norm clip. This tests whether the recorded first gradient can detect a detached priority computation.

The recorded first gradients rejected the detached computation in **all 96 fits that use learned priorities**. These are the 24 seeds each of Next, Opposite, Sampled and Partner. All 72 fits using Mean, Eligible or Max gave the same derivative after this deletion, as expected. The [comparison counts](receipt.json) concern the first update. They do not measure the importance of the routing term for transfer.

### Direct tests of the reduction

The [control suite](controls.py) checks two small artificial tables and the first actual training pair, including empty responses, singletons, forced actions and nonsplitting tests. It checks 11,340 parameter derivatives, 63 network directional differences and 68,320 logits after permuting names, test positions and polarities. [Separate tests](reductions.py) compare 25 finite differences of the reduction, detect use of the opposite answer's eligibility set and exercise a branch without any eligible purchase. [Control counts](controls.json) report these cases separately.

At a tie, a maximum need not be differentiable. The test supplies one, two and three equal winners with independent message coordinates, checks the equal-share subgradient directly and perturbs the tied coordinates together. A first-winner implementation gives the same scalar in this test but fails the message derivative check.

## When even a correct-looking parameter gradient is inconclusive

The Max condition computed 94,371,840 coordinate maxima during fitting. Of these, 5,700,276 had exactly two maximizing tests and 351,461 had three. None had four. That gives **6,051,737 ties**, about 6.41%. These are latent coordinates, counted at every training step, including repeated presentations of a menu. They do not add purchases to the measurement budget.

This additional check was prompted by a discrepancy in the excluded pilot. The numerical implementations produced different maximizing sets for [24 of 7,680 coordinates](ties-pilot.json) at the pilot's first update. The initial check had expected these sets to agree. We retained the [exact differences](ties-pilot.jsonl.gz) and checked the cause on the 24 study seeds. Training and deployment are unchanged.

For each test, sort its two possible answer records. The record consists of the integer cell size, number of fixed completions certifying a name in that cell, both one-answer margins and the total. If two tests have equal sorted records, the shared cell maps and commutative sum give identical messages for every parameter choice in real arithmetic. Their derivatives with respect to those shared parameters are identical too. Moving a fixed total of subgradient mass between those copies has no effect on that parameter derivative in real arithmetic.

The [first-update tie audit](ties.py) compares the candidate sets for each latent coordinate over all 24 first batches. The default command verifies the exact reference record. To inspect a different numerical stack, use `--emit` to omit this last record comparison and `--raw` with a new output path to keep the exact differences. Across 184,320 coordinates, [586 maximizing sets differed](ties.json). The largest absolute message difference was below $4.45\times10^{-16}$. In every differing set, all winners in the union had the same sorted records. The integer reader checks each case from the original support and the [raw differences](ties.jsonl.gz). Each line of the compressed JSON file includes the seed, batch location, proposed opening, first answer, latent coordinate, test identifiers and exact hexadecimal floating-point values.

| PyTorch winners | NumPy winners | Changed coordinates |
|---:|---:|---:|
| 2 | 1 | 533 |
| 3 | 1 | 31 |
| 3 | 2 | 22 |

Using the first winner in PyTorch left the opening logits exactly unchanged. All 24 alternative initial parameter gradients were within $2\times10^{-12}$ of their saved counterparts. None matched bit for bit. The largest scalar difference was below $1.19\times10^{-19}$. This explains the need for both direct derivative tests and exact replay. This analysis covers only the initial batches. It does not concern the separate rounding and tie rules used to select tests during deployment.

## Deliberately damaged records

Recreate the excluded pilot and five modified copies in fresh work directories.

~~~sh
python -B -m experiments.pooling.train work/pooling-pilot --pilot
python -B -m tools.poolingfit.tampering work/pooling-pilot work/pooling-damage
python -B -m tools.poolingfit.ties work/pooling-pilot --pilot
~~~

The [damage tests](tampering.py) refresh each modified archive's local metadata and recompute digests. The cheap shape, norm, cost, legality and summary checks still pass. The [rejections](tampering.json) identify the stronger checks that detect each change.

| Change | Detected by |
|---|---|
| Remove Next's priority gradient, then restore its norm | Manual first gradient |
| Substitute Opposite's fit and trace for Next's | Reconstructed first rewards |
| Reverse the last Max gradient | Full gradient comparison |
| Replace a sampled history 3, 4, 2 with the legal order 3, 2, 4 | Reconstructed action stream |
| Move one Partner weight to the next float | Final parameter comparison |
