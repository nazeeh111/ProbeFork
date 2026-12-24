# Learning to choose experiments and report every survivor

Can one terminal reward teach an agent both which measurement to buy and how to justify the diagnosis? This exploratory [ProbeFork](../../README.md) study trains a 22-parameter policy on circuit faults. The agent can name the wrong candidates, claim an unsupported diagnosis or give an invalid reason to keep investigating.

**All twelve readers in a targeted follow-up passed an exact check for every realizable noiseless history of one to four measurements.** On optical systems the agents certified 51.80% of cases. Every other report correctly named a test that could still separate candidates. Measurement selection remained weak. Classical entropy selection with an exact interpreter certified 66.21%.

## Try a conclusive tie

Run from the repository root with the Python standard library.

```sh
python -m tools.joint.manifest
python -m tools.joint.demo --mode count --system 2 --truth 3 --budget 3
python -m tools.joint.demo --mode basis --system 2 --truth 3 --budget 3
```

The two agents choose different measurements and arrive at the same two candidates, 3 and 11. The first agent calls the case identified and earns −1. The second correctly reports that no available test can distinguish these candidates and earns +1. Replace `--truth 3` with `--truth 11` to check why.

Use `JointPolicy.released(seed=101, mode="basis")` from [portable.py](portable.py) as a callable on a public `Observation`. The simulator retains the hidden row. [Reproduction instructions](REPRODUCE.md) cover the Gymnasium submission interface, the Stable-Baselines3 evaluator, training and independent checks.

## What the agent sees

Each trial uses the full budget of three or four distinct tests. Correct identification or proof of irreducible ambiguity earns +1. An accurate unresolved report with a separating test earns 0. Every other report earns −1. In all cases the agent must propose the entire surviving set. It receives a public prediction table and its own readings, with substantial supplied structure. Features include mismatch counts, soft split balances, the size of **its proposed set** and the minority response count for each test on that set. Training supplies no target masks, verdicts, separators or optimal actions.

Every fit uses 384 updates of 48 paired systems drawn from a pool of 1,536 circuits, for 36,864 episodes. Conditions share random streams within each seed. We evaluate every final checkpoint.

| Policy on 320 optical systems | Exact set | Certified | Unsupported claim | Available to an ideal reader |
|---|---:|---:|---:|---:|
| Untrained | 0% | 0% | 100% | 21.10% |
| Independent row draws | 8.33% | 0% | 91.67% | 20.53% |
| Shared mismatch pattern | 100% | 9.63% | 2.97% | 20.39% |
| Shared count, selector frozen | 100% | 12.74% | 7.15% | 21.10% |
| Shared count, selector ignores outcomes | 100% | 15.14% | 5.03% | 21.90% |
| Shared mismatch count | 100% | 17.40% | 4.99% | 23.83% |
| Count with hand-chosen verdict coordinates | 100% | 51.80% | 0% | 51.80% |

The [original results](evidence/rates.csv) and [later intervention](evidence/basis/rates.csv) include both arms, both budgets, every hidden row and twelve training seeds, giving 245,760 trials per row. Certification counts verified identification and ambiguity. Unsupported claims count rejected declarations of either kind. Invalid unresolved reports are tracked separately. The untrained agent includes every row and breaks zero-logit ties toward identification. That convention affects unsupported claims in runs that never receive feedback.

## The exploration result reverses with initialization

The [original comparison](PROTOCOL.md) varied how candidates share random inclusion draws. At uniform initialization, a history with $K$ independent groups has probability $2^{-K}L/9$ of an accepted report, where $L$ is the number of valid final actions for the correct set. With a fixed −1 baseline, an all-invalid batch produces zero gradient. The [conditional calculation](PROOFS.md) predicts an 87.82% mean probability that independent rows never receive feedback on the initialized streams. Eleven of twelve runs stayed silent. Every count run received feedback, with median first acceptance at episode 32.

Count sharing gained 17.40 percentage points in certification over independent rows. Available evidence rose only 3.30 points [−3.91, 13.06]. Neither the frozen-selector comparison nor removal of feedback from the selector clearly resolved a certification gain. The [95% intervals](evidence/estimates.csv) use 10,000 crossed bootstrap resamples of whole training seeds and apparatuses, conditional on the fixed training pool.

The [secondary comparison](SENSITIVITY.md) was added after observing early training signals. It varies the initial inclusion probability for **every** mismatch count and the return baseline. When $F$ of $K$ groups should survive, the probability of proposing exactly those groups is $p^F(1-p)^{K-F}$. For 16 independent rows, reducing $p$ from 1/2 to 1/16 raises this probability for one to three survivors and lowers it for four or more. Under the fixed baseline, that change lowered the [predicted mean probability of silence](evidence/sensitivity/signals.csv) from 87.82% to $2.47\times10^{-12}$. The [count-minus-row contrast](evidence/sensitivity/estimates.csv) changed sign on the same optical systems.

| Initial probability | Baseline | Count certified | Row certified | Difference in points [95% interval] |
|---|---|---:|---:|---:|
| 1/2 | Fixed | 17.40% | 0% | +17.40 [10.31, 27.78] |
| 1/2 | Moving | 17.55% | 1.31% | +16.24 [12.82, 22.34] |
| 1/16 | Fixed | 15.58% | 40.68% | −25.10 [−38.29, −13.32] |
| 1/16 | Moving | 13.55% | 24.11% | −10.56 [−22.36, −0.91] |

With the sparse prior and fixed baseline, rows received their [first acceptance](evidence/sensitivity/signals.csv) later than counts (median 800 versus 25 episodes), yet certified more in every seed. They exposed more conclusive evidence (60.38% versus 27.96%) and made more unsupported claims (19.68% versus 10.43%). Their [signed return](evidence/sensitivity/rates.csv) was higher, 0.210 versus 0.032. With the sparse prior and moving baseline the signed-return interval included zero for the difference. Earlier feedback alone does not predict the better final agent.

## What the reporting guarantee covers

Only two original count readers passed the [universal validity test](evidence/certificates.csv). Nine recognized singletons and could name a remaining experimental option, yet failed every conclusive tie. After inspecting those failures, we tried one [invertible change of optimization coordinates](BASIS.md). It deliberately centers features at the boundaries between one and two candidates and between zero and one dissenting row. All seven verdict coefficients remain learned. The policy family and initial behavior are unchanged. The optimizer sees different gradients.

All twelve [new readers](evidence/basis/certificates.csv) passed. On optics, 25.94% of trials yielded verified identification, 25.86% verified ambiguity and 48.20% a valid unresolved report. Certification rose by [34.41 points](evidence/basis/estimates.csv) [19.76, 47.81] over the original count condition. These agents certified 45.80% on new circuits, 47.79% on rewiring and 24.36% on larger circuits. The proof concerns deterministic reports on finite noiseless tables under [specified tie handling](DEPLOYMENT.md). It gives no guarantee for corrupted readings or raw device descriptions.

[All entropy tie rules](GREEDY.md) span 63.36% to 68.61% average optical certification with perfect interpretation. The basis agents [trailed even the lower extreme](evidence/greedy/estimates.csv) by 11.56 points [0.83, 22.75]. Rollout and full planning reached 73.28% and 75.96%. Three agents provably choose an entropy maximizer on every open history through 22 candidates. Several can prefer a useless measurement even with two candidates.

## When maximizing reward suppresses evidence

![On a 24-row example, adaptation on A raises signed reward from four to eight and reduces available evidence from sixteen rows to eight.](incentive.svg)

[One construction](MATCHING.md) changes a single detector while preserving every indexed fixed-batch profile, batch return and the ideal adaptive optimum. Freeze a reader that always fails on conclusive ties. A selector can gain reward by leaving evidence unresolved. The normalized reward gain and the sacrifice of evidence can both approach one, even when purchases must split an open state until resolution or exhaustion. Voluntary early stopping removes the difference between arms while preserving the loss of evidence. These are optima with a fixed reader. The learned selector itself missed them.

On the original optical systems we froze each count reader and solved for the best selector. In [79.52% of 15,360 cases](evidence/conflict/summary.csv) indexed by seed, system, arm and budget, signed reward and available evidence had no common optimizer. The average sacrifice of evidence was 30.62 points [20.88, 41.09], even breaking reward ties in favor of more evidence. The [diagnostic](CONFLICT.md) and [second matched example](PAIRED.md) distinguish incentives for acquiring evidence from the correctness of the verifier.

## Evidence and license

The study is exploratory and follows earlier ProbeFork results on the same populations. Every final checkpoint and trajectory is included, including failures. The 132 fits used 4,866,048 episodes. A second training loop repeated 24 fits. Recorded optimization time totals 402.10 CPU seconds including repeats and the pilot, excluding startup, verification, interrupted work and evaluation.

The [audit](REPRODUCE.md) independently replays 5,452,800 evaluation trials. A separate NumPy implementation reconstructs [9,216 count and basis updates](evidence/derivatives.json). All 884,736 training trajectories agreed. Across 312 stored snapshots the largest absolute coefficient discrepancy was below $3\times10^{-13}$ on the reference run. These are software checks on the same machine. The code, new policies and generated simulations are released under [Apache 2.0](../../LICENSE) with the repository [notice](../../NOTICE).
