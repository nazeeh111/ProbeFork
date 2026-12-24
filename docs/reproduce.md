# Reproduce ProbeFork

Start at the root of the complete repository. The wheel contains the environment, two compact trained components, both finite-population samplers and two recorded datasets. The source checkout also contains the experiment programs, full evidence, paper, formal proofs and demonstration. Unless a command says otherwise, write new work under `work/`. Keep `results/` unchanged for comparison.

| Goal | Entry point | Requirements |
|---|---|---|
| Play a scientific example | [Offline lab](../demo/README.md) | A browser with JavaScript |
| Test all four simulators with a learned policy | `make smoke` | Python 3.11+ |
| Check the release files | `make verify` | Python 3.11+ |
| Rerun the Gym tests | `make test` | Python and [optional packages](../pyproject.toml) |
| Fit two small policies on fresh circuits | `make example` | Training packages and a C++17 compiler |
| Recompute paper numbers from the saved tables | `python -BS -m paper.tabulate --check` | Python 3.11+ |
| Audit all main episodes | [Replay the study](#replay-the-study) | NumPy for fingerprints, PyTorch and C++17 for policy execution |
| Start again from initial weights | [Refit the policies](#refit-the-policies) | Training packages and C++17 |
| Verify the mathematical claims | [Check finite statements and formal proofs](#check-finite-statements-and-formal-proofs) | Python, with extra tools for some checks |

The [claim ledger](claims.md) distinguishes prior design decisions, exploratory analyses, exact facts and sample estimates. A byte check cannot establish a scientific claim by itself.

## Set up

The dependency-free route runs from a checkout without installing anything.

~~~sh
python3 -BS -m tools.evidence
python3 -BS -m tools.check_portable
python3 -IBS tools/replicate.py --examples --summary-only
~~~

The first command checks every file listed in [SHA256SUMS](../SHA256SUMS). Use `--evidence-only` to restrict it to results, packaged data and supplemental evidence. This checks integrity relative to a manifest obtained from a trusted copy. It does not authenticate the distributor. The second command runs all 128 candidate trials on eight independently executable menus, checks proof acceptance and rejection, and exercises both packaged policies. The third uses a second solver with no project imports.

For the learning studies, create an isolated environment. These examples use a POSIX shell. The Makefile is optional. If the environment's interpreter is `python`, set `make PYTHON=python` or export `PYTHON=python`.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[train,gym,sb3,test,paper]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.native
python -m pytest -q
~~~

No GPU, hosted model API or payment is required. Importing the package does not build native code. The learning experiments use `work/native/kernels.so`, built with `CXX` or `c++`. The native batch implementation is for at most 24 candidates, 25 columns and eight purchases. The exact Python solvers are separate. Their cost can grow exponentially. A numerical checkpoint is not needed to check a finite mathematical example.

For the archived learning results the reference CPU was arm64 macOS with Python 3.12.13, NumPy 2.5.5, PyTorch 2.15.0 and safetensors 0.8.0, using a single library thread. The API checks also used [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/tree/8ba8c3a63bb4e000b7f33923f43d292acac07be1), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3/tree/0cdcd200deef06b9ad0af72f6ddfb07c06c6df39) and [SB3 Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/tree/a8af63682070df0bda9707400b2e971055600910) from source. Version ranges allow use on other systems. A bitwise replay depends on the CPU libraries, tensor batching and compiler. If a replay differs, retain its outputs and identify the first different action or gradient. Do not change the release to make it pass. See [floating-point sensitivity](provenance.md).

The [numerical bank](smol.md) and [frozen language-model activations](text-policy.md) are included. Training from these inputs works offline after dependency installation. Acquire the specified GGUF files and llama.cpp revision only to rebuild the caches or run the native language-model parity tests. The corresponding tests skip when those external inputs are absent. Inspect the skip summary. A skipped check is not a verified result.

## First training run

~~~sh
python -m examples.train_transfer work/first-run
~~~

This creates fresh circuit and optical families, fits two selectors on the same draw schedule, reopens the weights, and evaluates the final policies, initialization and classical methods over **all** hidden rows. It defaults to 32 training systems, eight transfer systems, 48 updates and one optimization seed. The [example](../examples/train_transfer.py) also accepts `--steps`, `--systems`, `--test`, `--seed` and `--mode structure`. Use a new output directory each time. Treat the run as a local integration check. The principal results use much larger fixed samples.

To test the separate Gymnasium integration use `python -m examples.maskable_ppo --output work/ppo`. It trains on the verdict track. The [archived trial](../results/sb3/rollouts.json) exposed a policy that always answered unresolved. Run the [external agent](../examples/pipe_agent.py) with `python examples/pipe_agent.py examples/circuit/mux.json` to test an isolated policy process. The wire protocol enforces the information boundary for a cooperating caller. It does not confine arbitrary executable code.

## Replay the study

Use a fast integrity check before the full calculation.

~~~sh
python -m experiments.provenance
python -BS -m tools.studychecks.strata
python -BS -m tools.studychecks.components
python -m experiments.stats results/paths work/selection-tables
python -m experiments.provenance --replay --progress work/main-replay
~~~

The [pinned ledger](../results/audit/provenance/ledger.json) binds the numerical policies, design, code, checkpoints, references and the typed arrays in 76 archives. Full replay regenerates each measurement choice from the saved weights and checks each resulting survivor set. Progress receipts allow an interrupted replay to resume on verified panels. [Provenance](provenance.md) explains how released evaluation differs from the initial implementation. [Independent rescoring](../tools/rescore/README.md) supplies a second implementation of the analyses.

Inspect the actual readings, policies and reports in these files.

| Location | Contents |
|---|---|
| [Datasets](../results/datasets) | Gzipped JSON Lines with generated apparatus, candidate library, measurements, response columns, screening and identities |
| [Oracles](../results/oracles) | Per-system reference values, forced openings, feasible depths and all-budget summaries for the two studied budgets |
| [Numerical weights](../results/weights) and [language weights](../results/text/weights) | Final safetensors and per-run update histories |
| [Action paths](../results/paths) | NumPy arrays with policy names, public columns, test choices, final support and full classes |
| [Learned reports](../results/reports) and [structured reports](../results/witness-reports) | Proposed survivor sets, logits, separators, calibration, labels and acceptance |
| [Summary tables](../results/tables) | Contrasts, per-seed values, calibration bins, false claims and policy performance |

For a panel archive, `traces[p,s,i,t]` is the index of the test bought by policy `p` on system `s` when the truth is `i` at step `t`. A value of −1 pads after stopping. Bit `i` of `columns[s,j]` is the response to test `j`. The archived `live` is the bit mask of remaining possibilities. Equality with `cell` means the evidence identifies one complete response class. To verify a deployment, check that the policy takes identical actions on still-indistinguishable rows. Merely checking each final set cannot exclude a truth-aware policy.

## Refit the policies

The [driver](../tools/study.py) prints executable commands before running them. Use `--show` to inspect the entire schedule. The output directory is a new results root, separate from the release.

~~~sh
python -BS -m tools.study --show all work/study
python -m tools.study generate work/study
python -m tools.study all work/study
python -m tools.compare_replay all work/study > work/comparison.json
~~~

- `generate` is optional. It reruns the original generation order and exclusions, independent simulation checks and reference solvers. It preserves fresh files under `work/study/generation/` and compares their records with the release. A different gzip byte stream can change the configuration digests of later cohorts. The downstream ledger uses verified copies of the original bytes. The [release comparison](../results/audit/regeneration.json) records the two streams for each archive.
- `all` uses the released cohorts even if generation was skipped. It fits all 120 primary numerical agents, evaluates and replays them, fits the two sets of twelve readers, and runs the 96 text-policy fits with evaluation and audits. It does not fetch model weights. Run `main`, `readers` and `text` in that order for separate stages. With `--released` the last two can instead use existing numerical paths, for example `python -m tools.study readers work/readers --released`.
- `tools.compare_replay` takes the corresponding stage and output root. It compares training windows, checkpoint tensor contents, calibration and typed arrays, as well as the score tables. It ignores optimizer wall and CPU time, field order in safetensors and array-container compression. It is intentionally strict about floating-point discrepancies.
- For training alone, run `python -m experiments.refit numerical work/refits/numerical` and `python -m experiments.refit text work/refits/text`. The default expects every seed and checkpoint. A `--seeds 101` diagnostic is a subset. Use `--check-only` in the same scratch folder to recheck the rerun against the release. The [comparison receipts](../results/refits) omit duplicate copies of the full trained tensors.

All three stages were also checked from initialization on the recorded CPU stack. Inspect the comparisons for [120 numerical selectors](../results/refits/main.json), [twelve general and twelve structured readers](../results/refits/readers.json) and [96 prompt selectors](../results/refits/text.json). These are same-code reproductions. Reusing the packaged projections and text feature banks does not rerun the full base language models. See [prompt parity](text-policy.md) for that separate check.

Keep an interrupted run. On restart, the fitters verify complete checkpoints. If a crash left a log with no valid checkpoint, preserve the incomplete pair in a separate scratch directory before retrying just that fit. Do not merge unmatched files from different trajectories. The numerical design ledger rejects missing or reordered condition sets. Starting in a fresh directory is the simplest independent reproduction.

### A separate implementation

~~~sh
python -m tools.retrain --data results/datasets --out results/replication --verify
python -m tools.retrain --data results/datasets --out work/new-replication
~~~

The [internal learning replication](learning-replication.md) has a separate learner, six different seeds, a disjoint training sample and 192 new optical systems. It still shares the project, physical model assumptions and open-weight input. Reproducing an update at an existing seed and transferring from a different implementation to fresh systems answer different questions.


## Secondary analyses

Run `python -m experiments.native` first for the compiled selector studies. The commands use independent output roots. Reading the corresponding protocol before inspecting a contrast is important. The analyses below include exploratory work proposed after looking at earlier results.

### Adaptive planning and individual cases

~~~sh
python -m experiments.lookahead results/datasets results/weights work/plans
python -m experiments.planning_stats work/plans
python -m experiments.coverage work/cases
python -m tools.rowcheck --published --against work/cases
python -m experiments.retention work/retention-run
python -m experiments.retention_stats work/retention-run
python -m tools.keepcheck --published
~~~

The [lookahead study](../experiments/LOOKAHEAD.md) simulates both answers to each possible next question. The [coverage audit](diagnosis.md) binds the original main trajectories to a complete replay ledger. The [retention study](../experiments/RETENTION.md) compares with the **released** rollout archive in its original batching. All original choices must match before measuring regressions. See [the census](census.md), [policy suffixes](../tools/suffix/README.md) and [common-opening bounds](../tools/common/README.md) for separate finite claims.

The [independent retention replay](../tools/keepcheck/README.md) reads public neural decisions. Use `python -m tools.keepcheck.scores work/keep-scores` followed by `python -m tools.keepcheck work/keep-scores` to recompute those decisions. The [joint-priority examples](../tools/keepcheck/JOINT.md) are separate constructed cases.

### Identify the contribution of each decision

The [prefix replay](../experiments/PREFIX.md) starts from the original 76 numerical archives. Compile its separate C++17 kernel. The [independent projection algorithm](../tools/prefixcheck/README.md) needs NumPy 2 alone.

~~~sh
python -m experiments.prefix --build
python -m experiments.prefix results/prefix --check
python -m tools.prefixcheck
~~~

For the [fresh controller experiment](handoff.md), regenerate the new systems, score all 48 numerical policies, build the fixed strategies and calculate the crossed contrasts. Use the original released weights and one CPU thread. The generation command includes the 16 earlier catalogs as exclusions.

~~~sh
python -m experiments.native
python -m experiments.catalog experiments/handoff/cohorts.json work/reproduction/handoff/data --exclude results/datasets/*.jsonl.gz
python -m experiments.handoff.evaluate work/reproduction/handoff
python -m experiments.handoff.analyze work/reproduction/handoff
python -m experiments.handoff.analyze results/handoff --check
python -m experiments.handoff.evaluate results/handoff --check
python -m tools.handoffcheck --regenerate
python -m tools.handoffcheck.probes
~~~

The [independent comparison](../tools/handoffcheck/README.md) starts from physical records, reconstructs the public features, independently evaluates the selectors and checks the complete traces. The strict CPU comparison assumes matching numeric libraries. The [NumPy analysis](../experiments/handoff/analyze.py) can replay the released statistical tables without Torch. The released raw archives bind model digests and logical arrays separately from ZIP compression. The producer checks evaluation inputs and treats changed records as errors.

### Train on the five-test census

~~~sh
python -BS -m tools.profile_panels --export work/compact.tsv.gz
python -m experiments.census build
python -m experiments.strict.train work/strict-run
python -m experiments.strict.evaluate work/strict-run
python -m experiments.strict.analyze work/strict-run
python -m experiments.strict.evaluate work/strict-run --check
python -m experiments.strict.analyze work/strict-run --check
~~~

The [size-transfer study](strict.md) uses the [census graphs](census.md). The five conditions share twelve fresh seeds. Add `--refit` to the training command for a second training pass checked against all existing runs. Use a separate folder with `--smoke` on both train and evaluate for a short pipeline check. A pilot is excluded from full analysis.

The [independent audit](../tools/strictcheck/README.md) reconstructs training and deployment without importing the study programs. The [follow-up](../experiments/confirmation/PROTOCOL.md) uses entirely new optimization seeds.

### Replicate the size-transfer comparison on 64 fresh seeds

~~~sh
python -m experiments.confirmation.train work/history-check --history
python -m experiments.confirmation.train work/fresh-comparison
python -m experiments.confirmation.evaluate work/fresh-comparison
python -m experiments.confirmation.analyze work/fresh-comparison
python -m experiments.confirmation.evaluate results/confirmation --check
python -m experiments.confirmation.analyze results/confirmation --check
python -BS -m tools.studychecks.confirmation
python -B -m tools.confirmcheck --cache work/confirmation-refits > work/confirmation-replay.json
cmp work/confirmation-replay.json tools/confirmcheck/receipt.json
python -m unittest tools.confirmcheck.test_replay
~~~

The [historical control](../results/confirmation/preflight/pilot.log) uses the earlier seed 1009. It must stay in a separate directory from the new fits. With `--smoke` on all three study commands, a separate run of seed 907 checks the pipeline. The full trainer accepts `--seeds` for sharding and `--refit` for direct comparison of existing runs. The standard-library study check recomputes the rational size weights, seed signs, medians and decisions. The separate [optimizer replay](../tools/confirmcheck/README.md) uses the training dependencies to refit 192 checkpoints, rerun deployment and check the contrasts. The [results](strict.md#the-64-seed-follow-up) distinguish the earlier result from the fixed follow-up.

### Learning from the response table

~~~sh
python -BS -m tools.incidencescope
python -m experiments.native
python -m experiments.incidence.train work/incidence-study
python -m experiments.incidence.data work/incidence-study --generate
python -m experiments.incidence.evaluate work/incidence-study
python -m experiments.incidence.analyze work/incidence-study
python -m experiments.incidence.evaluate results/incidence --check
python -m experiments.incidence.analyze results/incidence --check
python -B -m tools.incidencecheck.breakdown
python -B -m tools.incidencecheck --refit --regenerate
~~~

The [one-bit rule](../tools/incidencescope/README.md) checks both first choices on the 38-mask problem, both policies and 90 partial histories through order five. The [training experiment](incidence.md) is on 16-row systems. It uses the original training data and needs the earlier [handoff sample](handoff.md) to exclude repeated systems. The data command re-executes all four menus of every system. Add `--refit` to the trainer to compare every saved update, final tensor, chosen test, multiplier and reward with a repeated run in the same folder. To distribute the work over several CPU processes, pass disjoint lists of optimization indices to `--seeds`. The evaluation command requires every fit. The smoke example uses a different directory. The [independent replay](../tools/incidencecheck/README.md) derives its inputs from labeled counts and checks optimization and deployment separately.

### Transfer to six tests with identical fixed diagnoses

~~~sh
python -BS -m tools.namedpopulation
python -BS -m tools.named_panels --export probefork/data/named.tsv.gz
python -BS -m tools.named_panels --verilog
python -m experiments.namedsix.evaluate --build
python -m experiments.namedsix.evaluate work/six-run
python -m experiments.namedsix.analyze work/six-run
python -m experiments.namedsix.evaluate results/namedsix --check
python -m experiments.namedsix.analyze results/namedsix --check
python -m tools.transfercheck --weights --parity
python -m tools.transfercheck.pointwise
python -BS -m tools.twoleft
~~~

The [evaluation](named-transfer.md) needs the original and size-transfer checkpoints. The engine requires C++17, the digital replay Icarus Verilog. Omit `--verilog` for an optical check only. The [second scorer](../tools/transfercheck/README.md) recomputes the inputs, logits, direct and rollout decisions, budget costs, information bounds and all 427 contrasts. Use [the population guide](../tools/namedpopulation/README.md) for orbit enumeration from scratch.

### A common hidden case on two instruments

~~~sh
python -m experiments.correspondence.data work/pair-run --generate
python -m experiments.correspondence.reference work/pair-run
python -m experiments.correspondence.train work/pair-run
python -m experiments.correspondence.evaluate work/pair-run
python -m experiments.correspondence.analyze work/pair-run
python -m experiments.correspondence.reference work/pair-run --check
python -m experiments.correspondence.evaluate work/pair-run --check
python -m experiments.correspondence.analyze work/pair-run --check
~~~

The [common-case study](correspondence.md) runs two local controllers on the same truth. Each has its own budget. Its joint optimum is computed separately from the intersection under marginal optimality. For a shared budget with **independent** truths see [the deadline study](shared-budget.md) and [six MaskablePPO runs](../examples/POOLED.md).

### What the partner changes

~~~sh
python -m experiments.quartet work/quartet-run
python -m experiments.variance work/variance-run
python -m experiments.partners run work/partners-run
python -m experiments.partners check work/partners-run --refit
~~~

The [quartet](pairing.md) integrates over all stochastic histories. The [variance check](../experiments/VARIANCE.md) uses common minibatches at frozen weights. The [assignment intervention](../experiments/PARTNERS.md) retrains with 24 systems drawn twice per update. It has a separate conventional control at that exposure. The [independent implementation](../tools/gradcheck/README.md) includes analytic moment checks, separate update derivatives and replay commands.

### Change the training distribution

A full new run includes rejection sampling. The shell expansion for the challenge must list the sixteen prior archives in filename order. The independent check also excludes fingerprints from the context and recording populations.

~~~sh
export LC_ALL=C
python -m experiments.contexts work/context-run/data
python -m experiments.catalog experiments/challenge.json work/context-run/challenge --exclude results/datasets/*.jsonl.gz
python -m experiments.curriculum check work/context-run --reference
python -m experiments.curriculum train work/context-run --gradients
python -m experiments.curriculum evaluate work/context-run --gradients
python -m tools.check_contexts work/context-run --refit
~~~

Use `python -m tools.check_contexts results/contexts` to check only the data. The `--runs`, `--strict`, `--window` and `--refit` options add progressively more of the policy verification. The [design](../experiments/CONTEXTS.md) fixes the physical candidates and optimal counts within each substitution pair. The substitution also changes other input statistics. See [the curriculum analysis](curriculum.md).

### Learn the reports and assign credit

The [joint training instructions](../tools/joint/REPRODUCE.md) specify the original, sensitivity and changed-coordinate runs, supplied features, optimizer and independent gradient checks. The [credit experiment](credit.md) uses those frozen controls and gives a new selector one more bit of terminal supervision. It starts from the published circuit data. To exclude overlaps in the new optical samples it also reads the original catalogs and all six context and challenge populations.

~~~sh
python -m experiments.incentives.data work/credit-run --generate
python -m experiments.incentives.reference work/credit-run
python -m experiments.incentives.train work/credit-run
python -m experiments.incentives.evaluate work/credit-run
python -m experiments.incentives.analyze work/credit-run
python -m experiments.incentives.evaluate work/credit-run --check
python -m experiments.incentives.analyze work/credit-run --check
~~~

Each signed control must reproduce its original trajectories exactly. A separate `--smoke` training directory exercises eight updates of each condition for one seed. It is ineligible for full evaluation. Two different projects inside the study used 64 of the same seed **numbers** for the homometric test and a circuit control with independently authored hardware. The [cross-study check](../results/audit/cross-study.json) compares every actual response table and found no matching fingerprint. Neither analysis trains on those samples.

### Recorded data and model failures

~~~sh
python -m experiments.recordings build work/measurements
python -m experiments.recordings evaluate work/measurements
python -m tools.check_recordings work/measurements/data --paths work/measurements/paths --tables work/measurements/tables
python -m tools.error_study results/datasets work/errors
python -m tools.check_reader
python -m tools.check_designs
~~~

Check the [recorded-data provenance](../probefork/data/recordings/CREDITS.md), [selection protocol](../experiments/RECORDINGS.md), [fault model](robust.md) and [third-party hardware study](../tools/netlists/README.md). Hardware replay at the source level uses Icarus Verilog and Yosys. The archived observations require neither program. The fault and error experiments have different meanings for success. Both are separate from a new laboratory replication.

## Check finite statements and formal proofs

~~~sh
python -BS -m tools.check_hierarchy --through 4
python -BS -m tools.check_rows --through 4
python -BS -m tools.check_rows --ratio --through 4
python -BS -m tools.sixlast --rebuild
python -BS -m tools.highstarts
python -BS -m tools.sixcheck.seven
python -BS -m tools.sixcheck --recount --reference tools/sixlast/summary.json
python -BS -m tools.check_priority_case
python -BS -m tools.rowcheck --published --exhaustive
python -BS -m tools.check_quartet
python -BS -m tools.check_correspondence
python -BS -m tools.check_sparse
python -BS -m tools.onecolumn.named --check
python -BS -m tools.schedulecheck.reference --evidence results/audit/pooled.json
python -BS -m tools.schedulecheck.api_probe
python -BS -m tools.poolcheck.initial
python -BS -m tools.profile_panels
python -BS -m experiments.incentives.threshold
make proof-all
~~~

Where supported, add `--verilog` to execute independent digital simulations. The [formal guide](../formal/README.md), [core negative controls](../tools/leancheck/README.md), [replacement proofs](../tools/namedbound/README.md), [first-budget proofs](../tools/firstdeadline/README.md) and [finite refinement](../tools/refinement/README.md) cover different checks. The core guide lists the checked declarations, Lean toolchain, axiom policy and external mathematical assumptions. The refinement checks the integer inequality $8g\le N+2^k$ and replays its proof terms with additional kernel checkers. The converging family is a separate mathematical construction. It covers specific results. Manuscript proofs, finite enumerations, verified compiled code and theorem-prover checks are separate levels of evidence.

Further verification includes [minimum population searches](../tools/extrema/README.md), [the all-width criterion](width.md), [the price of a common opening](../tools/openings/README.md), [a possible measurement error](tolerance.md) and [two physical implementations](realizations.md). Exhaustive computations run longer than examples.

The [Gymnasium checks](../tools/gymcheck/README.md) require the SB3 extra. Run `python -m tools.gymcheck work/gym-fresh --refit` in a fresh directory to repeat all seven example optimizations and exercise the malformed-input controls. The [joint-outcome verifier](../tools/studychecks/README.md) uses NumPy to reconstruct both optical cohorts via `python -BI tools/studychecks/joint_paths.py`.

### Large instruments and raw calibration

~~~sh
python -BS -m tools.highstarts
python -BS -m tools.highcheck
python -BS -m tools.implicitcheck
python -B -m tools.implicitcheck --only gym
python -BS -m tools.calibrate
python -BS -m tools.calibrationcheck
python -BS -m tools.calibrationcheck.release
python -BS -m tools.calibrationcheck.between
python -BS -m tools.twoleft
python -BS -m tools.twoleft.classify
python -BS -m tools.twoleft.balance
python -BS -m tools.twoleft.duplicates
~~~

The [instrument review](../tools/implicitcheck/README.md) includes the conditional ranks of every feasible partial assignment at orders 3 through 6 and is the longest command in this block. The [calibration calculation](../tools/calibrate/README.md) uses integer posterior odds. The [independent calibration solver](../tools/calibrationcheck/README.md) enumerates small instruments. The two final measurement checks include deliberate changes to the encoder inputs and legal action sets.

### How observations affect choices on a target

~~~sh
python -BS -m tools.forecastcheck
python -BS -m tools.signalcheck --check
python -BS -m tools.maskcheck
sh tools/feedbackbound/check.sh
python -BS -m experiments.disclosure.evaluate work/disclosure-fresh
python -B -m experiments.disclosure.analyze work/disclosure-fresh
python -BS -m experiments.disclosure.evaluate results/disclosure --check
python -B -m experiments.disclosure.analyze results/disclosure --check
python -BS -m tools.disclosurecheck
python -BS -m tools.disclosurecheck.ties
python -BS -m tools.disclosurecheck.article
~~~

The [routing checks](../tools/forecastcheck/README.md), [finite noisy channels](../tools/signalcheck/README.md), [mask and count comparisons](../tools/maskcheck/README.md) and [Lean replay](../tools/feedbackbound/README.md) test separate parts of the argument. The compressed policy buys a common prefix at high orders. A [separate cost proof](../tools/forecastcheck/COSTS.md) explains when imposing it costs extra.

For the [catalog intervention](../experiments/disclosure/PROTOCOL.md) the evaluator reads 12 archived physical collections and two censuses. It re-executes both models for each physical instrument pair, then optimizes and saves all 991,024 histories. Use `--cohorts optics` to run only the original apertures. Multiple processes can work on disjoint cohorts in the same fresh output directory. Analysis needs all 14 files and NumPy for the planned resampling. The [independent solver](../tools/disclosurecheck/README.md) uses only the standard library, reconstructs physical measurements from device parameters and checks that every decision uses only public observations. Its `--only optics` option covers the primary comparison. The last two commands examine tie sensitivity and verify the manuscript table and its interpretation.

### Threshold mixtures and transfer after the prefix

~~~sh
python -BS -m tools.mixture
PYTHONPATH=. python -BS tools/mixture/crosscheck.py --compare tools/mixture/checked.json
python -BS -m tools.mixture.replay --check
python -BS -m tools.mixturecheck
python -B -m tools.mixturecheck --only gym
python -BS -m tools.scalecheck.bridge
python -m experiments.scale.evaluate work/conditional
python -m experiments.scale.analyze work/conditional
python -m experiments.scale.evaluate results/scale --check
python -m experiments.scale.analyze results/scale --check
python -B -m tools.scalecheck
~~~

The [threshold checks](../tools/mixture/README.md) use a full planner and a sum of six finite problems. A [third implementation](../tools/mixturecheck/README.md) verifies the effect of withholding the arm and minimum costs with or without the common prefix. The Gym check is optional. The [handoff check](../tools/scalecheck/bridge.py) compares the remaining menu to original device readings.

The [size-transfer protocol](../experiments/scale/PROTOCOL.md) reuses the released primary weights. It needs the training extra for CPU inference. The two evaluation commands rebuild all feature vectors and scores from these weights. The archive includes full response graphs, policy action masks and exact tie-averaged outcomes. The [separate implementation](../tools/scalecheck/README.md) reads the checkpoint tensors, computes features, runs the models and checks the statistics. Numerical agreement across library versions and CPU kernels is sensitive to rounding.

### Sharp gap at the first unmatched budget

~~~sh
python -BS -m tools.tightdeadline
python -BS -m tools.tightdeadline.large
python -BS -m tools.tightdeadline.padding
python -BS -m tools.limitfamily
python -BS -m tools.limitcheck
python -BS -m tools.limitfamily --prime 3 --proposal 0 --trace
python -BS -m tools.oddprofile
python -BS -m tools.oddprofile.expansion
python -BS -m tools.densitycheck
~~~

The [finite checks](../tools/tightdeadline/README.md) examine the proof's local tests, label calculations and all 65,536 batches including the changed test on a reduced example. [The generator](../tools/limitfamily/README.md) constructs rows and verifies the exact number of compatible cases on the specified tree. Use the [separate counting implementation](../tools/limitcheck/README.md) to check the finite populations independently. The [mathematical argument](../paper/deadline-tight.tex) bounds every competitor in the limit, without solving the finite large tables.

The [larger-population check](../tools/tightdeadline/large.py) verifies the signals and two address orientations and optimizes the reduced 320-row problem. The [padding checks](../tools/tightdeadline/padding.md) use a separate three-class construction. They test the fixed matches, the cost of adding rows and 90 small optimization problems with partial tags.

The [reconstruction checks](../tools/oddprofile/README.md) compare odd populations with their exact batch means and include the 38-mask even counterexample. The second check builds a 768-row example and changes its size by one. Removing a singleton retains the labeled and named matches but breaks 144 profiles.

The [density audit](../tools/densitycheck/README.md) checks a 3,136-row reduction, adaptive projections, small field constructions and interpolation. The mathematical estimates for growing orders are in the [construction](../paper/dense.tex) and [proof for prescribed sizes](../paper/density.tex).

## Demo and manuscript

~~~sh
make demo
python -m demo.agent results/weights/smol-101.safetensors
python -m tools.check_deployment
python -BS -m paper.tabulate --check
python -BS -m paper.references --check
python -BS -m paper.metadata --check
python -BS -m paper.bundle --check
~~~

The [demo verifier](../demo/README.md) runs Node 18+ with no JavaScript dependencies. It compares the embedded experiments, state transitions and the handler behavior against Python. The next two commands test the embedded choices against the numerical model and compact deployment.

For a new article build run `make paper` with Matplotlib, NumPy, pdfLaTeX, BibTeX and the packages used by [main.tex](../paper/main.tex). The build uses no shell escape. It flattens the manuscript and compiles the actual submission sources again without BibTeX. It requires the two PDFs to agree byte for byte on the same toolchain. `make check-paper` also compares with the distributed PDF and archive. A different TeX installation can give a different PDF. For a fresh build preserving the originals use `python -BS -m paper.bundle --out work/paper-copy`. The [downloadable PDF](../output/pdf/probefork.pdf) and [source tarball](../output/probefork-arxiv.tar.gz) are local release artifacts.
