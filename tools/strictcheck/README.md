# Independent replay of training on fully matched menus

This internal replication of the [five-test study](../../experiments/strict/PROTOCOL.md) starts with the [census of response words](../../results/census/population.tsv), the [frozen scalar bank](../../results/models/smol-bank.npz) and the released training evidence. The checker implements the simulator, training loop and deployment separately, sharing the initialization convention, NumPy and CPU PyTorch. It never imports a study module or native kernel.

**Paired raised direct certification from 15.70% to 16.54% relative to Together.** Both methods present the same paired menus in every update. Paired subtracts half the sibling’s centered return when assigning credit. The improvement was positive in ten of twelve seeds. The other two planned contrasts leave the direction uncertain. **The [64-seed confirmation](../confirmcheck/README.md) did not reproduce the gain.** It used new optimization seeds and the same fixed populations.

| Held-out direct contrast | Mean difference in percentage points | 98.33% paired interval | Positive seeds |
| --- | ---: | ---: | ---: |
| Together minus Replaced | −0.349 | [−1.382, 0.689] | 6/12 |
| Together minus Apart | −0.412 | [−1.131, 0.325] | 4/12 |
| Paired minus Together | +0.841 | [0.097, 1.759] | 10/12 |

The effects refer to the [planned comparisons](../../results/strict/tables/contrasts.csv) on this particular set of training seeds. With one-step replanning, Paired reached 20.58% and Replaced reached 20.59%. The exact reference is 22.19%. The direct comparison with Together alone gives no general ranking of training methods. See the [method means](../../results/strict/tables/policies.csv) and [opening bounds](../../results/strict/tables/information.csv).

## Reproduce the audit

Run these commands from the repository root in an environment with the `train` extra installed. The full command reads [the results](../../results/strict/), repeats all 60 optimizations and checks the published evidence. It writes a JSON report to standard output and progress to standard error.

```sh
mkdir -p work
python -m tools.strictcheck > work/strict-audit.json
cmp work/strict-audit.json tools/strictcheck/receipt.json
python -m unittest tools.strictcheck.test_audit
```

The reference run used Python 3.12.13, NumPy 2.5.5 and PyTorch 2.15.0 on arm64. The [reference report](receipt.json) records the NumPy and PyTorch versions and source hashes. Replaying training uses one PyTorch CPU thread with deterministic algorithms. The first clipped gradient, choices, logged learning curves, final parameters and deployment scores must agree exactly. Differences in floating-point kernels can change trajectories.

An optional `--cache work/my-strict-fits` resumes optimizations you previously replayed. Begin with a new directory. Each completed fit has a receipt bound to its training data, source versions and numerical environment. Reusing one skips that optimization, so use only your own cache. The checker still reconstructs all exogenous draws, observations, returns, deployment decisions and tables. The reference report is an output for comparison. It cannot serve as the cache.

For a smaller check, `python -m tools.strictcheck.population` audits the menu library and `python -m tools.strictcheck.records` checks schedules, evidence and credit without replaying the optimizer. The [regression tests](test_audit.py) corrupt an episode ID, reward, multiplier and stop decision, then change a tied opening to another legal action. They also check measurement costs against a literal decision tree across 120 orders and exercise percentile interpolation.

## Which population is measured?

| Rows | Representatives | Ordered pairs | Use |
| ---: | ---: | ---: | --- |
| 12 | 52 | 5,760 | Held out |
| 14 | 300 | 25,344 | Held out |
| 16 | 1,560 | 161,280 | Training and diagnostic |
| 18 | 950 | 105,216 | Held out |
| 20 | 476 | 58,752 | Held out |

[The census checker](../check_census.py) independently enumerates the supports and their multiplicities. [The population check](population.py) recomputes every labeled one- and two-test histogram, all 32 indexed batch profiles and the best continuation after each of five first tests. All 3,338 representatives pass those matches and require distinct optimal starts. None preserves the set of identified **names** across every fixed batch under the aligned row order. Equal profiles describe counts.

The Replaced control redraws the added test on old singleton rows. The checker reconstructs each sampled completion by combinatorial rank, preserving the old columns, doubletons and number of positive answers. The control retains the following properties by chance.

| Property retained | Representatives of 1,560 | Ordered-pair weight of 161,280 |
| --- | ---: | ---: |
| Labeled pair histograms | 17 | 1,536 |
| All indexed profiles | 5 | 480 |
| Disjoint optimal first actions | 231 | 22,096 |
| All three properties | 4 | 416 |

All four retaining every property reproduce the original pair up to swapping arms. Replaced changes several matching and selection conditions together. A difference against this control cannot identify the effect of any single condition.

## What is checked?

The [training table](../../results/strict/tables/training.csv) covers 23,040 optimization steps and 2,211,840 episodes. Across 6,635,520 padded decision slots the agents bought 6,623,285 measurements and identified 500,949 cases during training. Counts and hashes are reconstructed. CPU and wall times are checked against the original logs only.

1. [Draws and evidence](records.py) reconstruct the 48 pairs per update, row alignment, random arm order, common column permutation and independent action noise. Apart shifts complete second-arm episodes by 192 updates. Scattering those episodes to their original IDs recovers the same exposure as Together. A separate count tracks measurements that were actually used.
2. [Optimization replay](refit.py) uses a support of five-bit words for each state. The scorer sees only public features of its current arm. A hidden word supplies the response after the choice. The reward requires a single surviving word. The replay recomputes centered rewards, sibling credit, entropy, gradients and all 384 Adam updates. Each of five methods has twelve seeds. The development pilot is excluded.
3. [Deployment](deploy.py) scores 1,846 distinct feature vectors for 60 fitted and twelve initial models. It includes entropy and entropy with exact last-step choices. A support-based dynamic program evaluates both branches with each of the 120 global priorities. One-step planning simulates direct continuations, then replans when acting. Every reported opening, direct count, replanned count and set of maximizing choices is checked. Branch sizes give actual measurement costs, including early stops.
4. [Table reconstruction](tables.py) weights the two arms equally and the rows uniformly within each arm. The held-out denominator is 195,072 ordered pairs. Repeated priorities, menus, rows and symmetry copies do not count as independent replicates. The checker reconstructs all information bounds, individual seed rates and method means with fractions. It checks integer counts and fraction strings exactly and floating table entries to absolute tolerance `1e-14`.

The direct and replanned evaluations each cover 59,282,880 combinations of representative arm, policy and priority. Counting every hidden row gives 1,001,735,040 cases per evaluation. The implementation shares identical subtrees. The receipt's `mean_measurements` gives the exact mean cost per episode by method and population.

## Planned comparisons

The three contrasts use **direct certification** averaged over held-out sizes with their population weights. Each of 20,000 paired bootstrap samples draws twelve optimization seeds with replacement using PCG64 seed 88973. The checker converts draws to seed multiplicities, computes integer sums on a common denominator and interpolates the two order statistics at each percentile. The three planned intervals use tails of 1/120. The remaining 261 comparisons use descriptive 95% intervals. All 264 intervals and all 888 rows of the [per-seed table](../../results/strict/tables/per_seed.csv) are checked. Variation is conditional on these fixed populations and measures training-seed uncertainty.

Size changes rule out full-table relabeling across the split. Features and subproblems can recur. This retrospective follow-up tests transfer in row count at fixed width and budget. Circuit and aperture realizations share the same tables.
