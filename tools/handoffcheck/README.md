# Handoff study replay

This checker reconstructs the [policy handoff experiment](../../experiments/handoff/PROTOCOL.md) from individual system descriptions and the original weights. The experiment follows an analysis of earlier outcomes. Its three planned comparisons concern new aperture systems, conditional on the twelve existing optimization runs.

Each letter specifies a decision rule. E chooses the most balanced split of rows and L uses the learned selector. A final X optimizes the last purchase and D optimizes the last two. The middle letter covers any remaining interior steps.

## Reproduce

Run the following commands from the repository root with Python 3.11 or later. The full replay uses NumPy 2, PyTorch and safetensors from the training environment. The CPU score check requires compatible float32 arithmetic.

```sh
python -B -m tools.handoffcheck --regenerate
python -B -m tools.handoffcheck.probes
```

The first command also calls the original generator at each declared seed. Omit `--regenerate` to check the pinned catalogs and all physical readings without repeating the generator search. The [second command](probes.py) compares the first real aperture against a scalar solver at both budgets and tests 13 changes to features, schedules, decisions, terminal sets, model labels and physical predictions.

Two narrower checks are available. Append a directory containing a copy of the release to replace the default `results/handoff`. The checks enforce the original inputs and scores.

```sh
python -BS -m tools.handoffcheck --cohorts-only --regenerate
python -B -m tools.handoffcheck --recorded
```

The first needs only the standard library and checks the population. The second needs NumPy 2 and uses the archived logits. It still checks their fingerprints, every feature, every recorded decision and the reported results. A complete replay emits the [summary](evidence.json) on standard output. It writes no changes to the release.

## What is checked

Across the twelve files the replay covers 412,917 open decision states, 348,855 feature-bank entries, 16,745,040 logits and 11,534,336 policy episodes. Histories with the same menu, remaining budget and survivors share one decision state. Feature vectors are counted once per bank.

1. [Population](population.py) verifies all 16 prior catalogs, recomputes the system keys and distance fingerprints including controls, and checks each new cohort in order. The 512 aperture systems, 256 phase systems and 256 adders use consecutive seeds with no skips. It uses the [independent optical calculation](../pairaudit/cohorts.py) and simulates each adder and fault on all 1,024 input vectors.
2. [Geometry](geometry.py) reconstructs every reachable menu, survivor set and remaining budget, including ones no policy chooses. It computes all 34 public features and checks that each bank contains exactly the distinct eligible vectors sorted as little-endian float32 bytes. [Scoring](panels.py) authenticates 36 original fits and regenerates 12 initializations. The full check verifies every logit in blocks of 2,048 on one CPU thread using the independent [tensor implementation](../transfercheck/models.py).
3. [Policies](policies.py) rebuilds the 176 decision schedules from the design. Rules with identical prefixes follow one shared branch until their decisions diverge. The checker computes optimal conditional scores, tests the one- and two-purchase suffixes, and compares all test choices and final candidate sets. The adaptive reference minimizes total purchases among maximizers. The fixed reference uses the first optimal subset in lexicographic order, skipping tests that are no longer informative.
4. [Reports](reports.py) reconstructs all per-system arrays and four [tables](../../results/handoff/tables). It averages the two upgrades within each system, then the two budgets where specified. The three planned contrasts share 20,000 draws of the Cartesian product of 12 optimization seeds and 512 systems. The checker adds integer counts and computes the two percentile endpoints at $1/120$ and $119/120$ of the empirical distribution. Numerical table entries must agree to within $10^{-13}$. Other comparisons are descriptive. A difference between two deterministic policies contributes one unseeded row.

## Aperture results

The estimates and two-sided 98⅓% percentile intervals below are differences in percentage points of certification. The first two give the budgets equal weight. The third uses four purchases.

| Comparison | Difference | Interval | Positive seeds |
| --- | ---: | ---: | ---: |
| ELX minus EEX | +2.27 | +1.77 to +2.77 | 12 of 12 |
| ELX minus LLL | +1.38 | +0.72 to +2.09 | 12 of 12 |
| ELD minus EED | +0.30 | −0.50 to +0.94 | 9 of 12 |

ELX versus EEX compares learned interior decisions with entropy after a common opening and before the exact last decision. ELX versus LLL changes the opening and end together. Its mean masks a reversal across budgets. It gives −0.43 points at three purchases and +3.20 at four. Those separate results are descriptive.

At budget four ELD versus EED changes only the second decision before two optimized purchases. The interval includes zero. At budget three those schedules coincide. On that shorter horizon, replacing the final two decisions by exact planning adds 5.56 points over EEX and 1.88 over ELX.

The summary also records two orders for changing the opening and last rule, through LLX or ELL. Each decomposition sums to the same ELX minus LLL difference in every seed and system. The components can depend on the order. The comparison does not identify an effect of pretraining or establish superiority to all classical policies.
