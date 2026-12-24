# Independent replay of the incidence study

The [study protocol](../../experiments/incidence/PROTOCOL.md) compares three training procedures and their shared untrained initialization. The [model](../../experiments/incidence/policy.py) scores candidate measurements from the current binary response table. This checker calculates the same inputs from labeled word counts, implements the network with separate tensor operations and regenerates the random draws for every update.

Use the project root and Python 3.11 or later. The numerical commands use the [training dependencies](../../pyproject.toml). Exact float32 training replay requires compatible CPU arithmetic. The reference environment used Python 3.12.13, NumPy 2.5.5, PyTorch 2.15.0 and safetensors 0.8.0 on macOS arm64. The checker uses one CPU thread. No command changes the release.

~~~sh
python -B -m tools.incidencecheck.probes
python -B -m tools.incidencecheck.inference
python -B -m tools.incidencecheck.breakdown
python -B -m tools.incidencecheck --refit --regenerate
~~~

The first command runs scalar, symmetry and gradient checks. The second checks the crossed resampling on three synthetic cases. The third recounts successes directly from the purchased response bits. The last runs the full audit and compares the [receipt](evidence.json). Omitting `--refit` checks the existing fit fingerprints, training table and every deployed action while skipping full optimization. Omitting `--regenerate` still checks the physical predictions, the prior catalogs and every skipped seed.

Two narrower routes are available. The first uses only the standard library. The second repeats individual fits and accepts a list of seeds or modes.

~~~sh
python -BS -m tools.incidencecheck.population --regenerate
python -B -m tools.incidencecheck.fit --seeds 18101 --modes paired own pooled
~~~

## What information reaches a selector?

Fix any nonempty live outcome $u$ and let $v,w$ range over the two outcomes of each of $m$ tests. Distinct tests count separately even if they have identical response patterns. For each row $r\in u$ let $H_c(r,u)$ count the outcomes $v$ containing $r$ with $|u\cap v|=c$. Then the unnormalized first and second coefficients are

$$
\begin{aligned}
\sum_{r\in u}H_c(r,u)
&=\sum_{v:\,|u\cap v|=c}|u\cap v|,\\
\sum_{r\in u}H_c(r,u)H_d(r,u)
&=\sum_{\substack{v,w:\, |u\cap v|=c\\ |u\cap w|=d}} |u\cap v\cap w|.
\end{aligned}
$$

The divisors are $m|u|$ and $m^2|u|$. The [independent calculation](core.py) counts these intersections by bit operations. The second moment includes ordered pairs with $v=w$. For the pooled ablation the checker only needs the first coefficients and uses their outer product. The full selector averages squares of row messages. Pooled squares their average.

Thus pair laws determine the pooled inputs, and triples suffice for the full inputs. At a common history of $h$ observed tests, matching labeled laws through $h+2$ or $h+3$ respectively suffices. This is an upper bound on the required order. It need not identify the full labeled distribution. A permutation of the live rows changes no counts. Flipping one test exchanges its two outcome records and preserves the sum of their transformed vectors. Permuting tests permutes their scores. Carry the priority order along if comparing selected actions in the presence of ties.

[The probes](probes.py) independently list intersection sizes at every row and look up each learned message directly. They compare the resulting float64 scores and gradients to unrounded count contractions. The normalized float32 inputs, scores and gradients are also compared with the implementation under test. Cases cover widths 1, 4, 7 and 32, changes to excluded rows, row permutations, test permutations and polarity flips.

### A strict distinction on real inputs

In the [first training pair](../../results/datasets/matched.jsonl.gz), system 0, the one- and two-test response counts agree. Use two embedding coordinates indicating intersection sizes 1 and 3. Sum their two raw second moments with weights $1$ and $1/8$ over both outcomes of a test. This score is realizable with two units per hidden layer since $\operatorname{SiLU}(x)-\operatorname{SiLU}(-x)=x$. The exact scores of the competing tests are

| Zero-based test | Left | Right |
| --- | ---: | ---: |
| 1 | $319/11760$ | $319/11760$ |
| 3 | $3/98$ | $11/490$ |

All other scores are smaller. The unique selected tests are 3 and 1 even after rounding to millionths. The pooled rule with the same parameters has identical first scores across arms. These are explicit weights illustrating expressivity. There is no claim that this rule is optimal.

The [matched 16-row example](../suffix/twins.md) named `three_clone` has equal labeled laws through triples and identical full moment inputs at the opening. After one shared purchase the full second-moment inputs differ on 12 of 14 test outcomes, while the first inputs still match. A separate [38-row result](../../paper/incidence.tex) describes a limitation of scoring tests separately with an enlarged count vocabulary.

## Replaying the experiment

- [Fitting](fit.py) uses the original 1,536 paired circuit systems in file order. It regenerates every seed, index sample, shared truth and Gumbel tensor including the unused random draw in the original schedule. It checks all actions, surviving rows, rewards, multipliers, baseline updates, losses, entropies, gradient norms and cumulative digests. It compares each first clipped gradient and all final parameters byte for byte. The independent implementation uses PyTorch for differentiation, clipping and Adam. Only the interface probes import the policy being tested. No code here imports the incidence trainer.
- [Population checks](population.py) recompute system and distance keys from 19 earlier catalogs including control menus. They reuse the [independent optical calculation](../pairaudit/cohorts.py) and [adder simulation](../handoffcheck/population.py). The extra regeneration option calls the original physical generator for each seed and compares the returned family and search counters. The one skipped aperture seed, 94000145, repeats a prior base-menu distance signature. Equality of this signature suffices for exclusion.
- [Deployment](deployment.py) recomputes learned scores on columns in the original order. It promotes float32 moment inputs to float64, rounds scores to the nearest millionth with ties to even, and only then applies the independently generated priority permutation. Each decision is a function of the menu, surviving set and remaining budget shared by compatible truths. The [earlier independent solver](../handoffcheck/policies.py) supplies the adaptive and fixed optima and classical decisions. All saved opening scores, individual purchases, costs and terminal sets are checked.
- [Reports](reports.py) check every system contribution and every table row. [Inference](inference.py) uses integer differences on 64 outcomes per seed and aperture system across both arms and budgets. It draws the 16 seed indices and 320 system indices separately on each of 30,000 shared draws and takes the Cartesian product. The interpolated percentiles are at $1/120$ and $119/120$. Only the three planned aperture contrasts use these intervals. They condition on the shared training pool.
- [Negative controls](diagnostics.py) work on in-memory copies. They perturb the training draw digest, actions, reward, multiplier and first gradient, and then a root score and three individual decisions. The checker must reject every change.

## Replay results

The 48 fits reproduced all 18,432 updates, 1,769,472 training episodes and 6,009,905 actual purchases. The six deployment archives contain 2,826,240 episodes across 640 systems, both arms, two budgets and 69 policies. The replay checked 1,146,880 recorded opening logits and recomputed 5,287,321 legal logits in 1,389,921 open model states. The [receipt](evidence.json) gives the counts by cohort and all 16 seed differences for each planned comparison.

The primary estimates below are differences in percentage points of certification on apertures, giving the two budgets equal weight.

| Paired compared with | Difference | 98⅓% interval | Positive seeds |
| --- | ---: | ---: | ---: |
| Initialization | +21.139 | +15.605 to +26.558 | 16/16 |
| Own training baseline | −0.097 | −0.665 to +0.411 | 6/16 |
| Pooled row messages | −0.038 | −0.509 to +0.364 | 10/16 |

Only the comparison with initialization meets the planned positive-evidence criterion. The other intervals include zero and support no conclusion of equivalence.

## When certification and identification move in opposite directions

[A separate calculation](breakdown.py) packs each candidate's seven predictions into a word. A truth is certified if every rival with a different complete word disagrees on at least one purchased test. A certificate identifies one candidate if the complete word is unique. Otherwise it certifies an ambiguity. This calculation uses the actual tests and the original responses, independently of the saved survivor sets.

The table shows Paired minus initialization in percentage points of **all** episodes. Each row averages over both arms and the 16 seeds. These budget-specific breakdowns are descriptive.

| Systems | Purchases | Identified | Certified ambiguity | Total certified |
| --- | ---: | ---: | ---: | ---: |
| Aperture | 3 | −4.90 | +16.58 | +11.69 |
| Aperture | 4 | +14.30 | +16.29 | +30.59 |
| Phase | 3 | −4.00 | +15.66 | +11.65 |
| Phase | 4 | +13.23 | +16.33 | +29.56 |
| Adder | 3 | −11.91 | +5.13 | −6.79 |
| Adder | 4 | +24.42 | +5.69 | +30.11 |

At three purchases on adders, the paired fit certified fewer truths in every seed. Unique identifications fell from 17,365 to 7,606 and certified ambiguities rose from 1,932 to 6,131. The net change was −5,560 out of 81,920 episodes. The opening with optimal continuation improved by 1.43 points, while the difference in performance relative to that continuation was −8.22 points.

Only 10,656 of the 81,920 adder episodes had a repeated complete word, compared with 71,616 of 163,840 aperture episodes. Among just the adder episodes with repeated words, certification rose from 18.13% to 57.54%. The direction of the total depends on both the class-specific changes and the mix of complete words.
