# Does paired training transfer to new optical systems?

This internal replication uses a fresh circuit training pool, a fresh optical test pool and six new optimization seeds. It addresses the two primary contrasts in the [study protocol](../experiments/PROTOCOL.md). It measures the chance of a correct singleton diagnosis or a complete class of indistinguishable candidates under a uniform prior.

**The trained policy transferred. A benefit from subtracting the partner return remains uncertain.** Paired training improved the certified fraction over initialization by **30.42 percentage points** (97.5% crossed interval +21.09 to +37.15). Its advantage over conventional RL was **0.66 points** (−1.02 to +2.11). It beat conventional RL on four seeds and lost on two. The interval allows both modest harm and modest benefit.

| Policy | Three queries | Four queries | Equal average | Mean queries used | Certificates per query |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialization | 26.74% | 54.39% | 40.57% | 3.232 | 0.126 |
| Conventional RL | 50.38% | 90.26% | 70.32% | 3.324 | 0.212 |
| Paired RL | 51.48% | 90.48% | 70.98% | 3.328 | 0.213 |

Each policy was evaluated on 73,728 trajectories, including all 16 truths in each menu. Paired training yielded 29,149 singleton diagnoses and 23,184 certified ambiguous classes. Conventional RL yielded 29,118 and 22,728 respectively. The nominal gain of 487 certificates thus comprised 31 additional singletons and 456 additional classes in aggregate. The within-seed contrasts below are in percentage points.

| Paired minus | 401 | 409 | 419 | 431 | 443 | 457 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initialization | +31.23 | +28.20 | +11.90 | +34.16 | +38.44 | +38.57 |
| Conventional RL | +1.98 | −2.25 | +0.91 | −0.90 | +2.24 | +1.99 |

Both learners used 221,184 training episodes over six seeds. Conventional RL made 757,126 measurements and paired RL made 757,942. Training took 41.8 and 41.3 CPU seconds respectively. Wall times were 969.6 and 1,050.8 seconds on a shared machine. These measurements include optimizer setup and omit data generation, bank construction, evaluation and replay.

## Study design

[The replication code](../tools/retrain.py) independently implements sampling, the learning objective, policy optimization, greedy decision trees, consistency filtering, scoring and statistical analysis. It uses the same simulator family, frozen prediction tables from that generator, [numerical encoder and scorer](smol.md), pretrained activation bank and native feature kernel as the main experiment. This is internal implementation replication. Neither an outside group nor an independent physical apparatus contributed data.

The [replication split](../experiments/replication.json) contains 1,536 circuit systems for training and 192 optical systems for testing. Each system has 16 candidate mechanisms and two matched seven-query menus. The loader checks the counts, seed ranges, split metadata, one-column substitution, equality of the refined partitions and uniqueness of supplied system and table identifiers across records. Only the prediction columns enter the rollout. The scorer receives public features and an informative-action mask.

For each seed, both learners start at the same weights. They see the same replacement samples of 48 circuit systems and 48 uniform hidden rows per update. Within a pair the two arms share the truth and draw independent Gumbel noise. Across learners all these random draws are identical. Each learner runs 384 Adam updates at learning rate 0.005, alternating horizons three and four. The loss averages across episodes. It sums log probabilities and entropy over actual decisions, with a local entropy bonus of 0.005 and a gradient norm cap of one. Completed episodes contribute zero for every padded step. There is no validation-based checkpoint selection.

For episode $i$ and its partner $j$, the weight on the log probability is

$$
(R_i-b_h)-\alpha(R_j-b_h).
$$

The conventional update uses $\alpha=0$ and the paired update uses $\alpha=0.5$. Each horizon's running mean $b_h$ starts at 0.5 and incorporates 5% of its current batch mean after the update. The partner term has zero expected contribution to the focal score gradient conditional on the system and truth because the actions use independent noise. The included Bernoulli test shows how reusing the same action noise can violate this argument.

At evaluation, greedy search expands one node per reachable history. A separate replay filters explicit row predictions and checks every trace for valid actions, stopping and agreement between truths with the same history. A surviving set earns credit exactly when it equals the full signature class of the truth. The deterministic interpreter supplies this diagnosis. The policy learns measurement selection.

The analysis averages over truths, arms and budgets within each optical system before differencing policies. Each of 10,000 bootstrap draws independently resamples six training seeds and 192 systems with replacement and takes the mean of their Cartesian product. Both contrasts use the same draws from seed 81281. The two-sided 97.5% percentile intervals use a Bonferroni adjustment for the two primary contrasts. They condition on one shared circuit training pool. Six optimization seeds provide limited information about tail behavior. These results apply to the stated noiseless finite libraries and public numerical representation.

## Reproduce or audit

Use the repository root, the frozen `reptrain.jsonl.gz` and `repoptics.jsonl.gz` under `results/datasets/`, and the shared `results/models/smol-bank.npz`. Point `--data` and `--out` at the input and run directories if the archive is elsewhere. The run records exact package versions and input SHA-256 digests in `inputs.json`. Build the native kernel once if needed.

```sh
python -m experiments.native
python -m tools.retrain --data results/datasets --out work/retrain/run
python -m tools.retrain --data results/datasets --out results/replication --verify
python -m pytest -q tests/test_retrain.py
```

Training creates a fresh output directory. Verification reads an existing directory, regenerates the schedules and initialization, recomputes both first gradients, checks every training trace, reloads every checkpoint, regenerates the greedy traces and compares the entire summary. It does not re-optimize the later updates. Exact gradient hashes are sensitive to library and CPU arithmetic. A fresh run on another platform can be compared by its estimates and uncertainty.

Each seed directory contains the following evidence.

| File | Contents |
| --- | --- |
| `initial.safetensors` | Initial state dict including the frozen bank |
| `schedule.npz` | Zero-based system indices and truth rows by update and pair |
| `streams.json` | Digests of indices, truths, Gumbel draws and unused shuffle offsets |
| `{standard,paired}/steps.csv` | Horizon, prior baseline, certificates, measurements, entropy, loss and raw gradient norm by update |
| `{standard,paired}/episodes.npz` | Sampled actions and binary rewards by update, pair and arm |
| `{standard,paired}/train.json` | Coefficient, first trace and gradient digests, exposure totals, wall and CPU times |
| `{standard,paired}/final.safetensors` | Final state dict after the last optimizer step |
| `greedy.npz` | Optical decisions, responses, final survivor masks and diagnoses |

In `greedy.npz`, array axes run in order of policy (initial, standard, paired), budget (3, 4), optical system, arm (left, right) and truth (0–15). Actions and responses add a last axis of length four. Query indices are zero-based and padding is −1. Bit $i$ in a survivor mask denotes candidate $i$. Diagnosis 0 means unresolved, 1 a singleton and 2 a certified class of at least two candidates. The archive root holds `summary.json` with seed-level estimates, contrasts and the limits of each interval.
