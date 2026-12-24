# Checking the switch to an optimal continuation

This independent replay starts from the [original numerical transcripts](../../results/paths). It checks every [handoff count](../../results/prefix/data), the [policy table](../../results/prefix/policies.csv), the [individual replicates](../../results/prefix/seedwise.csv) and all 660 [contrasts](../../results/prefix/contrasts.csv). It uses Python 3.11+ and NumPy 2. No trained model or compiled solver is loaded.

~~~sh
python -B -m tools.prefixcheck
python -B -m unittest tools.prefixcheck.test_prefix
~~~

Run from the repository root. Add `--print` to see the recomputed [receipt](checks.json). The [tests](test_prefix.py) include a repeated-word class, a voluntary stop that forgoes three possible certificates and a policy whose action illegally depends on the hidden row.

## Independent calculation

1. [Verify the original ledger](inventory.py), all 76 archive digests, cohort membership, policy roster and order, then the names and indices on every handoff array. The 11,264 menu–budget entries have 158 policies each and cover 29,203,456 policy–system–truth episodes.
2. [Enumerate partial readings](projections.py) for every subset up to the budget. A ternary coordinate records an unseen test, a zero or a one. At full depth a cell earns its size when all its rows have the same complete signature. Work backwards, maximizing the sum of child scores over unused tests. A constant test merely spends a purchase. It cannot improve the optimum. Padding a short tree preserves its successes. Check complete classes, all prescribed openings, optimal counts, fixed counts and fixed-batch witnesses.
3. Replay each truth's actual measurements. At every step all rows sharing a history must choose the same action or stop. Reject any purchase after stopping or one that fails to split. At each handoff time $t$, count each active cell's precomputed optimum once, at its smallest row index. For earlier stops count only already resolved rows. Check every final survivor set. This reconstructs $H_t$ directly without summing local regrets.
4. [Take signed differences](reports.py) to obtain each step's loss. Weight left and right equally, use the random panel for ordinary cohorts and weight budgets equally for the average. Reconcile the [original per-seed results](../../results/tables/seedwise.csv), including the first and combined later regret. The last-step check also recovers all 876 overlapping groups of the [earlier repair audit](../suffix/evidence/traces.csv) and all 3,840 paired seed–system counts in its [optical breakdown](../suffix/evidence/frontier.csv.gz).

[The export](seedwise.py) sums integer counts over systems before dividing. Its 5,214 rows cover 11 cohorts at each budget and their average. The replicate field is blank for deterministic policies, 0–7 for the random policy and the original optimization seed for learned policies. Add `--export-seedwise` to create an absent seed table. The default command compares the existing file byte for byte.

## Interpreting the primary contrasts

Entries are gains in percentage points for the paired `smol` policy relative to each comparison. Positive stage values indicate that the paired policy gave up fewer attainable certificates at that stage.

| Comparison | First | Middle | Last | Total | Pointwise 95% interval for total |
|---|---:|---:|---:|---:|---:|
| Initialization | 8.85 | 13.71 | 4.14 | 26.70 | [22.64, 30.73] |
| Conventional training | 0.32 | 0.34 | 0.10 | 0.76 | [−0.25, 1.96] |
| Ordinary-menu training | −0.52 | 0.02 | −0.18 | −0.68 | [−1.38, 0.10] |
| Entropy | −0.92 | 2.56 | 2.57 | 4.22 | [3.38, 5.03] |
| Entropy rollout | −2.07 | −0.07 | −0.72 | −2.85 | [−3.58, −2.14] |

Rounding occurs after aggregation. The middle term combines one decision at budget three and two at budget four. The comparison with entropy changes sign by budget. Total success differs by +10.74 points at three and −2.31 points at four. The final disadvantage to entropy rollout equals all 1,761 certificates recoverable by repairing the paired policy's last decision, since rollout already chooses an optimal final split.

The [plan](../../experiments/PREFIX.md) specifies a retrospective diagnostic. Each policy determines which histories it reaches. These terms describe losses on the policy's own histories. They cannot identify a training mechanism or assign each missed row to a single cause. The [individual diagnosis audit](../../experiments/COVERAGE.md) asks a separate question.

The 60 optical intervals use 10,000 crossed resamples of 12 whole training seeds and 320 whole systems. Each draw preserves the paired comparison, arms, budgets and truths. We regenerate the specified index draws with NumPy seed 81281, gather sampled systems directly and interpolate the two empirical quantiles as exact fractions. The receipt's pooled optical gains use the common denominator 245,760. These intervals are descriptive. The [original primary comparisons](../../results/tables/contrasts.csv) used 97.5% intervals, which the checker reproduces separately.
