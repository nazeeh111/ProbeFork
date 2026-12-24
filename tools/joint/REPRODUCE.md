# Reproduce the terminal-reward study

Work from the repository root. These research tools and datasets ship in the checkout. Only the simulator is needed for running a released policy. No language model, downloaded weights, compiler or Python dependency is needed for this first check.

```sh
python -m tools.joint.manifest
python -m tools.joint.demo --mode count --cohort optics --arm left --system 2 --truth 3 --budget 3
python -m tools.joint.demo --mode basis --cohort optics --arm left --system 2 --truth 3 --budget 3
```

The first command checks the [SHA-256 inventory](SHA256SUMS) and the run and replay counts. The two examples execute policies through the actual `Episode` interface. The actor sees its public observations. Only the simulator has access to the hidden row. The printed diagnostics are computed after the final claim has been submitted.

The examples use seed 101. Both policies arrive at the same surviving rows, 3 and 11, through different measurements. No detector separates that pair. The count agent claims identification and gets −1. The basis agent certifies ambiguity and gets +1. Change `--truth` to 11 to see why a single row cannot be justified. These selected examples illustrate the rule. The experiment averages over every row and seed.

The [optional adapter](adapter.py) uses `ProbeFork-Submit-v0`. It takes the public prediction grid, readings and remaining budget. A terminal action encodes every candidate bit, a verdict and the optional separator. This interface exercises the full submission task. The adapter supports noiseless observations with a budget of one to four tests. The second command below also runs the Stable-Baselines3 evaluator on two parallel environments.

```sh
python -m pip install -e '.[sb3]'
python -m tools.joint.adapter --mode basis --seed 101 --sb3
```

To run the Gymnasium checks alone, use the `gym` extra and omit `--sb3`. The examples use the first system of each cohort as a compatibility check. The complete evaluation data use every system and truth.

## Replicate

Use the root project's `train` and `test` extras. A fresh local environment can be set up with these shell commands.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[train,test]'
python -m pytest -q tools/joint/test_joint.py
python -m tools.joint.reproduce pilot
```

The pilot uses eight training updates per fit at seed 107. It also runs the secondary designs, rebuilds diagnostics, and scores every row of the first eight training systems. It never uses the held-out cohorts. It writes under `work/joint-local/pilot/`. [Original pilot evidence](evidence/pilot) includes every trajectory. Those checks informed implementation and motivation for the next comparisons. Keep the pilot separate from inferential results.

```sh
python -m tools.joint.reproduce audit
python -m tools.joint.reproduce study
```

* **Audit** checks the distributed evidence without PyTorch or additional policy training. The verifier recomputes sampled rewards, reconstructs the count and basis updates with analytical derivatives, checks the first-signal calculations and exact reader certificates, independently recomputes greedy actions and submissions, regenerates statistics, and checks the counterexamples. The opt-in flag `--verilog` additionally runs the circuit replays. NumPy 2 or newer within the project range suffices for the standard audit.
* **Study** rebuilds from the data under `results/` in a separate directory, `work/joint-local/` by default. It requires Icarus Verilog (`iverilog` and `vvp`) on the search path for the physical cross-checks. It includes the pilot, the original joint comparison, the prior and baseline sensitivity, the optimization basis follow-up and the fixed-reader diagnostics. It writes model parameters, full trajectories, audit receipts and tables. Pass `--folder PATH` to choose a different study root. Use `audit --folder PATH` to recheck such a root. Fresh runs have their own timing and training-record hashes.

The runner pins common numerical libraries to one thread per process. Training uses PyTorch deterministic algorithms on CPU. Existing fit records are checked and reused when the program resumes. For a complete repeat use a new study folder. The local reference run used arm64, CPython 3.12.13, PyTorch 2.15.0, NumPy 2.5.5 and safetensors 0.8.0. The distribution's broad dependency ranges permit other combinations. Exact floating-point replication across different kernels or platforms is untested. Independent deployment replay uses the released dyadic coefficients and integer ranking. [Tie semantics](DEPLOYMENT.md) are part of the experiment.

The acquisition schedule comes from `experiments.train.schedule`. No native rollout kernel, named baseline, Smol model, pretrained embedding, solved partition or optimal action enters the forward or reward training calls. The training simulator uses the bit matrices of the declared tasks. The verifier reconstructs the warrant, and only the scalar reward enters the policy-gradient loss. The post-training audits are allowed to read the truth and the transcript. These are software checks and a second implementation on the same machine, with no claim of replication by a separate lab.

## Re-run one check

The individual modules accept the output folder as their first argument unless a stage is given. In the examples below the published data are read and any regenerated output must agree with the original. The separate fitting entry points `train`, `sensitivity` and `basis_train` support `--replay` to force full retraining and demand identical recorded results when rechecking an existing fit on the same stack. Only `train` and `referee` take the `training/` subdirectory directly.

```sh
d=tools/joint/evidence
python -m tools.joint.referee "$d/training"
python -m tools.joint.signals "$d"
python -m tools.joint.certify "$d"
python -m tools.joint.replay "$d" --seeds 101
python -m tools.joint.tables "$d"
python -m tools.joint.sensitivity_check "$d"
python -m tools.joint.sensitivity_eval replay "$d"
python -m tools.joint.basis_eval training "$d"
python -m tools.joint.gradients "$d"
python -m tools.joint.basis_eval replay "$d"
python -m tools.joint.greedy "$d"
python -m tools.joint.rank "$d"
python -m tools.joint.incentives "$d"
python -m tools.joint.incentives "$d" --examples --verilog
python -m tools.joint.penalties "$d" --verilog
python -m tools.joint.paired "$d" --verilog
python -m tools.joint.profiles "$d" --verilog
python -m tools.joint.on_device "$d"
```

`replay` treats a candidate as a binary word and ranks queries by squared signed imbalance. It imports no simulator, policy, optimizer or solver. A separate vectorized audit recomputes residual sets, report rewards and the condition that two identical observed histories must yield identical actions.

`on_device` executes a deterministic sample through the device simulators. It uses one system per cohort, one hidden row per seed, both arms and both budgets, giving 1,152 original, 192 basis and 288 secondary replays. These are cross-checks on archived evaluation trials. It also executes the adversarial circuits. `paired` compares the actual agent between logically equivalent chip and diffraction devices for all rows of each constructed arm.

`gradients` starts from the stored initial parameters and regenerates the two random streams in NumPy. It computes the selector's derivative using the weighted covariance of the prediction and the mismatch count. It explicitly differentiates grouped Bernoulli samples and categorical actions, computes the terminal reward, clips the gradient and applies the Adam update. Its basis implementation works in the transformed features directly. It checks all purchases, measurements, masks, verdicts and rewards on 884,736 training episodes. It compares 312 saved parameter snapshots over 9,216 updates. Any discrete disagreement or absolute coefficient error of at least $10^{-8}$ stops the audit. Different numerical kernels can affect this check.

On the reference run the largest discrepancies were $2.665\times10^{-14}$ for count at seed 179 and $2.984\times10^{-13}$ for basis at seed 251. Each rerun prints its own per-seed peaks. The saved receipts bind the trajectory hashes, number of comparisons and acceptance tolerance.

## File formats

All data in this directory are ordinary JSON, JSON Lines, CSV, text or NumPy arrays loadable with `allow_pickle=False`. Row, measurement, system and arm indices begin at zero. First accepted training episode counts begin at one.

| Path inside `evidence/` | Contents |
|---|---|
| `training/MODE-SEED.json` | Configuration, initial and final parameters, checkpoint log and SHA-256 of its trajectory archive. The fit timer covers the optimization loop, including rollouts and updates, and excludes startup, archive compression, scoring and auditing. |
| `training/MODE-SEED.npz` | Arrays `purchase`, `masks`, `claims`, `reward` indexed by update and episode within the batch. Each batch interleaves left and right menus for 48 paired draws. `systems` and `truth` have 48 entries per update. Budgets alternate three then four. |
| `signals.csv` and `certificates.csv` | First acceptance, neutral-trajectory prediction, run diagnostics and theorem checks. `covered` is a five-bit mask over mismatch counts present in accepted training submissions. `all_sizes` is the exact tie-aware test. Margins are simpler sufficient diagnostics. |
| `deploy/SEED.json` | Canonical parameters and cached exponential coefficients for exact comparison at inference. |
| `evaluation/COHORT-SEED.npz` | Raw greedy outcomes. The axes are method in `names`, system, arm (left, right), budget (three, four), truth and, for purchases, step. Every hidden row is evaluated. |
| `replay.jsonl` and `training-check.txt` | Independent greedy trajectory audit, and sampled training rewards checked with the package verifier. `decisions` and `claims` count distinct reachable history nodes within each evaluation tree. `trials` counts all truths. |
| `derivatives.json` and `episodes.json` | Per-fit analytical update receipts and the device replay design. Separate `episodes.json` files under `basis/` and `sensitivity/` describe their device checks. |
| `seedwise.csv`, `rates.csv`, `estimates.csv` | Per-seed rates, means and descriptive interval estimates. All rates have the full episode denominator. Positive unsupported claims and invalid unresolved reports are separate. |
| `sensitivity/` | The six extra prior and baseline conditions. Their training archive omits the redundant `systems` and `truth` arrays, available in `training/count-SEED.npz`. `refit/` holds receipts for the second-loop repetitions of the unmodified count and row runs. The tables include those two comparison conditions once. |
| `basis/` | The fixed-coordinate intervention. `certificates.csv` combines first-signal, validity and proof checks. `training/` records the optimized coordinates and their deployed coefficient equivalents. |
| `greedy/` | [Greedy diagnostic](GREEDY.md) with exact entropy tie minima and maxima, archived first-index and rollout baselines, and per-seed action counts. |
| `conflict/` | [Exact held-out optima](CONFLICT.md), apparatus descriptions, adversarial outcomes and matched diagnostics with [low-order](PAIRED.md) or [complete batch](MATCHING.md) agreement. |
| `pilot/` | Training-only implementation and smoke checks, excluded from the comparisons. |

A purchase byte encodes the zero-based measurement in the low seven bits and the response in the high bit. Byte 255 is padding. A mask has bit $i$ set for proposed row $i$. Claim code zero is identification, one is ambiguity and $2+j$ is an unresolved report naming separator $j$. The signed reward is −1, 0 or +1. The same encoding is used during fitting and evaluation.

The optional chart uses Matplotlib. Running `python -m tools.joint.figure work/incentive.svg` produces a vector version from the exact device evidence.

The numerical reference scripts refuse changed source populations and mismatched prior outputs. Existing receipts ensure consistency within this checkout. They do not certify historical execution times, external registration or independent authorship.
